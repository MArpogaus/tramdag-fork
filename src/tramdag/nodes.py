"""The node model: one TRAM regression per variable, alone or in a flow.

`Node` bundles a variable's intercept (transform parameters), monotone
transform and shift modules, and fits itself; `CausalFlowDAG` holds one per
node and the DAG lives in which parents each node reads. ``scores.py`` and the
read-outs read ``kind``, ``parents``, ``context``, ``shifts``, ``intercept``,
``ut`` and ``theta_shift`` by name.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import copy
import io
import pickle
import time
import warnings
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from .callbacks import Callback
from .fitting import (
    DECREMENT_TOL,
    assemble_inputs,
    check_learning_rate,
    compute_newton_step,
    make_optimizer,
    map_chunks,
    polish_with_newton,
    run_lbfgs,
    seeded,
    split_validation,
    train_loop,
)
from .modules import LinearShiftModule, TermModule, VaryingCoefficientModule
from .sources import SourceNode
from .spec import (
    Intercept,
    LinearShift,
    NodeSpec,
    node_parents,
    spec_from_dict,
    spec_to_dict,
)
from .transforms import (
    logistic_log_prob,
    make_univariate_transform,
    ordinal_abduct,
    ordinal_log_prob,
    ordinal_marginal_init_theta,
    ordinal_sample,
)

# %% global variables ------------------------------------------------------------------
__all__ = ["Node"]

UNSCALED_LIMIT = 10.0


# %% private functions -----------------------------------------------------------------
def _find_unscaled_parents(node: Node, train_df: pd.DataFrame) -> list[str]:
    """List the continuous parents a network reads raw while far from unit scale.

    A network term reads its parents (a ``VC`` its modifiers) as their nodes
    represent them. A continuous parent is listed when its node has no
    ``input_scale`` and its training column has a magnitude above
    ``UNSCALED_LIMIT``. A lone node has no parent nodes, so it lists every
    such parent.
    """
    names = [
        p
        for p in node.network_parents
        if node.schema[p] == "continuous"
        and (p not in node.parent_nodes or node.parent_nodes[p].input_scale is None)
    ]
    return [p for p in names if np.abs(train_df[p].to_numpy()).max() > UNSCALED_LIMIT]


def _read_numeric_column(df: pd.DataFrame, c: str, context) -> np.ndarray:
    """Give the column ``c`` as a float64 array, or name it when it is not numeric."""
    try:
        return np.ascontiguousarray(df[c].to_numpy(dtype=float))
    except (TypeError, ValueError) as err:
        hint = "; give each row one fixed integer ID" if c in context else ""
        raise ValueError(f"column {c!r} is not numeric: {err}{hint}") from err


def _check_exact_ids(c: str, values: np.ndarray, column: Tensor) -> None:
    """Refuse a source that is not a non-negative integer the model dtype holds."""
    bad = (values != np.round(values)) | (values < 0)
    if bad.any():
        raise ValueError(
            f"column {c!r} must hold non-negative integer IDs, got {values[bad][0]}"
        )
    if (column.double().cpu().numpy() != values).any():
        limit = int(2 / torch.finfo(column.dtype).eps)
        raise ValueError(
            f"column {c!r} holds integers that {column.dtype} cannot hold "
            f"exactly; use IDs below {limit}"
        )


# %% public functions ------------------------------------------------------------------
def encode(values: Tensor, entry: str | int) -> Tensor:
    """Encode one column as a parent feature.

    ``entry`` is a schema entry: ``"continuous"`` stays raw, shape ``(n, 1)``;
    a level count one-hot encodes, shape ``(n, levels)``.
    """
    if entry == "continuous":
        return values.view(-1, 1)
    one_hot = nn.functional.one_hot(values.long(), num_classes=entry)
    return one_hot.to(values.dtype)


def schema_entry(node_spec: NodeSpec) -> str | int:
    """Give a node's schema entry: ``"continuous"`` or its level count."""
    return "continuous" if node_spec.kind == "continuous" else node_spec.levels


def check_columns(df: pd.DataFrame, cols) -> None:
    """Name the columns ``df`` lacks, before any tensor op would."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"the data frame lacks the column(s) {missing}; this needs "
            f"{list(cols)}, the frame has {list(df.columns)}"
        )


def check_level_values(name: str, values, levels: int) -> None:
    """Reject ordinal values that are not level indices of their node.

    ``bincount``, the cutpoint likelihood and the one-hot parent
    encoding all take the values as ``0..levels-1``; a 1-based or
    non-integer value would silently be truncated instead of failing.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return
    fractional = bool((v != np.round(v)).any())
    if fractional or v.min() < 0 or v.max() >= levels:
        raise ValueError(
            f"node {name!r}: an ordinal column holds the level indices "
            f"0..{levels - 1}, got values in [{v.min()}, {v.max()}]"
            f"{' (non-integer)' if fractional else ''}"
        )


def tensorize(
    df: pd.DataFrame, cols, levels: dict[str, int], dtype, device, context=()
) -> dict[str, Tensor]:
    """DataFrame columns -> one ``(n,)`` tensor each, in ``dtype`` on ``device``.

    A column named in ``levels`` is checked to hold level indices first,
    any other column to hold finite values. A column named in ``context``,
    a source, must hold non-negative integers that ``dtype`` holds exactly, such as
    image IDs.

    Raises
    ------
    KeyError
        If the frame lacks one of the columns.
    ValueError
        If a column is not numeric, an ordinal column is not a level index,
        a column holds nan or inf, or a source holds a negative or
        non-integer value, or an integer that ``dtype`` cannot hold.
    """
    check_columns(df, cols)
    out = {}
    for c in cols:
        values = _read_numeric_column(df, c, context)
        if c in levels:
            check_level_values(c, values, levels[c])
        elif not np.isfinite(values).all():
            raise ValueError(f"column {c!r} holds nan or inf values")
        out[c] = torch.tensor(values, dtype=dtype, device=device)
        if c in context:
            _check_exact_ids(c, values, out[c])
    return out


def write_checkpoint(path: str | Path, payload: dict, device) -> None:
    """Save ``payload`` plus a ``meta`` block with ``torch.save``.

    ``meta`` holds the tramdag version, the save time and the device. The
    payload pickles in memory, goes to a file next to ``path`` and then
    replaces ``path``, so a failed save leaves the file at ``path`` as it
    was.

    Raises
    ------
    ValueError
        If the spec does not pickle: a callable ``input_scale`` or a source
        ``load`` pickles only as a module-level function, a ``partial`` of
        one or an instance of a module-level class (docs/networks.md).
    """
    from . import __version__

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "tramdag_version": __version__,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
    }
    buffer = io.BytesIO()
    try:
        torch.save(payload | {"meta": meta}, buffer)
    except (pickle.PicklingError, AttributeError) as err:
        raise ValueError(
            "the spec does not serialize: a callable input_scale or source "
            "load must be picklable, a module-level function, a partial of one "
            "or an instance of a module-level class; define it at module level"
        ) from err
    staging = path.with_name(f".{path.name}.tmp")
    try:
        staging.write_bytes(buffer.getvalue())
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


# %% private classes -------------------------------------------------------------------
class _InputScale(nn.Module):
    """A node's frozen input scale over its own column.

    ``set_stats`` freezes the statistics from the training column once:
    ``"minmax"`` freezes lo/hi, ``"standardize"`` mean/std, and a callable
    keeps the raw training column and runs as ``fn(x, train)``, so its
    training statistics are always the frozen training data, never the
    batch's.
    """

    def __init__(self, method: str | Callable[[Tensor, Tensor], Tensor]):
        super().__init__()
        self.method = method
        if method == "minmax":
            self.register_buffer("lo", torch.zeros(1))
            self.register_buffer("hi", torch.ones(1))
        elif method == "standardize":
            self.register_buffer("mean", torch.zeros(1))
            self.register_buffer("std", torch.ones(1))
        else:
            self.register_buffer("train_column", torch.zeros(0, 1))

    def set_stats(self, column: Tensor) -> None:
        """Freeze the statistics from the raw ``(n_train, 1)`` training column."""
        if self.method == "minmax":
            self.lo.copy_(column.min(0).values)
            self.hi.copy_(column.max(0).values)
        elif self.method == "standardize":
            self.mean.copy_(column.mean(0))
            self.std.copy_(column.std(0))
        else:
            self.train_column = column

    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args) -> None:
        """Give the training column the shape of the checkpoint, then load it."""
        key = prefix + "train_column"
        if key in state_dict:
            self.train_column = torch.empty_like(
                state_dict[key], dtype=self.train_column.dtype
            )
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x: Tensor) -> Tensor:
        """Scale the ``(n, 1)`` column ``x`` by the method."""
        if self.method == "minmax":
            return (x - self.lo) / (self.hi - self.lo)
        if self.method == "standardize":
            return (x - self.mean) / self.std
        return self.method(x, self.train_column)


# %% public classes --------------------------------------------------------------------
class Node(nn.Module):
    r"""One TRAM regression of a variable on its parents, alone or in a flow.

    It is an intercept plus additive shift terms. The intercept produces the
    transform parameters $\vartheta$. The shift terms add up on the latent
    scale. The node-kind maths lives in the four methods ``log_prob``,
    ``sample``, ``abduct`` and ``marginal_theta``, in the module function
    ``encode`` and in the score derivative of ``scores``. The
    rest of the package reads ``kind`` or the schema entry to check, convert
    or display values.

    The node builds one module per shift term in formula order, so one
    seeded stream gives the same draws. Each shift names its own key: the
    parent, ``"a+b"`` for a joint CS (its sources follow the parents),
    the treatment for a VC. Two shifts with the same key raise. The
    ``intercept_module`` of the first term picks the intercept slot: the free
    theta_0, one joint net, or one net per parent summed in coefficient space.

    Parameters
    ----------
    name : str
        The node's column name.
    node_spec : NodeSpec
        Specification of the node.
    schema : dict[str, str | int]
        The parent schema, ``{parent: "continuous" | n_levels}``. It sizes
        the parent features: a continuous parent enters raw, an ordinal one
        one-hot over its levels.
    seed : int | None, optional
        If given, seeds the weight initialization from ``(seed, name)``. The
        weights are then those of this node in ``CausalFlowDAG(spec,
        seed=seed)`` with the default ``init``. Construction does not change
        torch's global RNG state. Without a seed, the weights come from
        torch's global RNG. A lone node always uses torch's default init;
        ``init=`` exists on [`CausalFlowDAG`][tramdag.CausalFlowDAG] only.

    Attributes
    ----------
    history : dict
        The fit history, see [`fit`][tramdag.nodes.Node.fit]. ``"train"`` holds
        the mean train NLL per epoch.
    calibrated : Tensor
        Boolean buffer, set by the first fit's calibration and kept in the
        checkpoint. It is a buffer, not a Python bool, so the flag rides in the
        state dict and a loaded node does not recalibrate on its next fit.
    meta : dict
        The provenance that [`load`][tramdag.nodes.Node.load] fills.
    context : tuple[str, ...]
        The sources that the node's terms read, in term order.
    entry : str | int
        The node's schema entry: ``"continuous"`` or its level count.
    parent_nodes : dict[str, Node]
        The parent nodes by name, which the flow sets. Each represents its
        own column for this node's networks ([`represent`][]). A lone node
        has none and encodes its parents by the schema.
    input_scale : nn.Module | None
        The frozen input scale of a continuous node with ``input_scale=``,
        which [`represent`][] applies; ``None`` otherwise. Its statistics
        are in the node's state dict.
    """

    def __init__(
        self,
        name: str,
        node_spec: NodeSpec,
        schema: dict[str, str | int],
        seed: int | None = None,
    ):
        super().__init__()
        with seeded(seed, name):
            self.name = name
            self.node_spec = node_spec
            self.kind = node_spec.kind
            terms = node_spec.terms
            self.parents = tuple(node_parents(node_spec))
            self.schema = {p: schema[p] for p in self.parents}
            if node_spec.kind == "continuous":
                self.ut = make_univariate_transform(
                    node_spec.transform, **node_spec.transform_kwargs
                )
                n_params = self.ut.n_params
            else:
                self.ut = None
                n_params = node_spec.levels - 1
            self.entry = schema_entry(node_spec)
            scale = node_spec.input_scale
            self.input_scale = None if scale is None else _InputScale(scale)
            self.intercept = terms[0].module(terms[0], self.schema, n_params)
            self.shifts = nn.ModuleDict()
            for term in terms[1:]:
                m = term.module(term, self.schema)
                if m.key in self.shifts:
                    raise ValueError(
                        f"node {name!r}: two shift terms have the key {m.key!r}; "
                        "give each one its own inputs or join them in one network"
                    )
                self.shifts[m.key] = m
        self.register_buffer("calibrated", torch.tensor(False))
        self.history: dict = {"train": [], "val": [], "val_epoch": [], "lr": []}
        self.meta: dict = {}
        self.parent_nodes: dict[str, Node] = {}

    def _list_term_modules(self) -> tuple[nn.Module, ...]:
        """Give the intercept module, then the shift modules in formula order."""
        return (self.intercept, *self.shifts.values())

    @property
    def context(self) -> tuple[str, ...]:
        """The sources that the node's terms read, in term order."""
        return tuple(self._map_sources())

    def represent(self, x: Tensor) -> Tensor:
        """Give the node's column as the networks of its children read it.

        ``x`` is the column, shape ``(n,)``. A continuous node gives it as
        ``(n, 1)``, through its frozen ``input_scale`` when it has one; an
        ordinal node gives it one-hot over its levels.
        """
        out = encode(x, self.entry)
        return out if self.input_scale is None else self.input_scale(out)

    @property
    def network_parents(self) -> tuple[str, ...]:
        """The parents that a network of the node reads, in term order."""
        read = [p for t in self.node_spec.terms for p in t.network_parents]
        return tuple(dict.fromkeys(read))

    def _list_readers(self) -> dict[str, Callable[[Tensor], Tensor]]:
        """Give the representation function of each parent a network reads.

        A parent node of the flow represents its own column; a lone node
        encodes its parents by the schema. A parent that only an ``LS`` or a
        ``VC`` treatment reads needs none: the term reads it raw.
        """
        return {
            p: self.parent_nodes[p].represent
            if p in self.parent_nodes
            else partial(encode, entry=self.schema[p])
            for p in self.network_parents
        }

    def _map_scaled_parents(self) -> dict[str, Node]:
        """Give the parent nodes with an ``input_scale`` that a network reads."""
        return {
            p: self.parent_nodes[p]
            for p in self.network_parents
            if p in self.parent_nodes and self.parent_nodes[p].input_scale is not None
        }

    def _map_sources(self) -> dict[str, SourceNode]:
        """Give the sources that the node's terms read, by name."""
        return {c: s for m in self._list_term_modules() for c, s in m.context.items()}

    def term_inputs(
        self, m: TermModule, values: dict[str, Tensor], reps: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Give one term module its view of a batch.

        The view holds every entry of ``reps``, the term's side columns from
        ``values``, and the raw encoding of each of the term's
        ``raw_parents``, which the term reads outside its network.

        Parameters
        ----------
        m : TermModule
            One term module of this node.
        values : dict[str, Tensor]
            The raw columns of the batch, each shape ``(n,)``.
        reps : dict[str, Tensor]
            The representation of each parent ([`represent`][]) and the
            loaded sources.

        Returns
        -------
        dict[str, Tensor]
            The ``feats`` that the term's hooks read.
        """
        return (
            reps
            | {c: values[c] for c in m._list_side_columns()}
            | {p: encode(values[p], self.schema[p]) for p in m.raw_parents}
        )

    def tensorize(self, df: pd.DataFrame, cols=None) -> dict[str, Tensor]:
        """DataFrame columns -> one ``(n,)`` tensor each, in the node's dtype.

        ``cols=None`` takes the node's own column and its parents. Ordinal
        columns, own or parent, are checked to hold level indices, and the
        node's sources to hold integers that the dtype holds exactly.

        Raises
        ------
        KeyError
            If the frame lacks one of the columns.
        ValueError
            If a column is not numeric, an ordinal column is not a level
            index, or a source holds an integer the dtype cannot hold.
        """
        cols = (self.name, *self.parents) if cols is None else cols
        entries = self.schema | {self.name: self.entry}
        levels = {c: e for c, e in entries.items() if e != "continuous"}
        p = next(self.parameters())
        return tensorize(df, cols, levels, p.dtype, p.device, self.context)

    def calibrate(self, train_df: pd.DataFrame, *, marginal_init: bool = False) -> Node:
        r"""Take the data-dependent state from the training rows, once.

        A continuous node maps its train ``range_q``/``1 - range_q`` quantiles
        (a transform option, set in ``transform_kwargs``, default 5%/95%;
        ``0.0`` is the min/max) onto the transform's pre-scaled domain. A node
        with an ``input_scale`` then freezes its statistics from its own
        column (minmax lo/hi, standardize mean/std, a callable's training
        column). A node whose network reads a parent with an ``input_scale`` needs
        that parent calibrated first; the flow calibrates in topological
        order.

        The first ``fit`` or ``fit_classical`` calls this when it has not run
        yet; a loaded node is already calibrated, and later fits on other rows
        reuse this state. Data on a new scale needs a new node.

        ``marginal_init`` additionally starts a simple intercept at the
        column's marginal: a Bernstein intercept at the Bernstein
        approximation of $\operatorname{logit} \hat F(y)$, an ordinal one at
        the marginal class log-odds; spline/affine intercepts and intercepts
        with parents or sources are untouched. The start rides on
        this method's guard, so a second ``fit`` (the next phase of a
        schedule) continues training instead of discarding the intercept it
        just trained.

        Parameters
        ----------
        train_df : pd.DataFrame
            Training rows with the node's column and its parents' columns.
        marginal_init : bool, optional
            Also set the calibrated start, by default ``False``: an
            uninitialized intercept starts at zuko's zero instead.

        Returns
        -------
        Node
            ``self``.

        Raises
        ------
        ValueError
            If the quantiles of a continuous node coincide, or a parent's
            ``input_scale`` is not frozen yet.
        """
        return self._calibrate(train_df, marginal_init=marginal_init, stacklevel=3)

    def _calibrate(
        self, train_df: pd.DataFrame, *, marginal_init: bool, stacklevel: int
    ) -> Node:
        """Check the frame, then calibrate once.

        Warnings point ``stacklevel`` frames above this method.
        """
        if bool(self.calibrated):
            return self
        self.tensorize(train_df)
        stale = [
            p for p, nd in self._map_scaled_parents().items() if not bool(nd.calibrated)
        ]
        if stale:
            raise ValueError(
                f"node {self.name!r} reads the parent(s) {stale!r} through their "
                "input_scale, which no fit has frozen yet; fit the flow, or "
                "calibrate those nodes first"
            )
        unscaled = _find_unscaled_parents(self, train_df)
        if unscaled:
            warnings.warn(
                f"node {self.name!r}: a network term reads the continuous "
                f"parent(s) {unscaled!r} raw, with values above "
                f"{UNSCALED_LIMIT:g} in magnitude; give each such parent node "
                "input_scale='standardize' in the flow, or scale the column "
                "before the fit, so the network sees inputs near unit scale",
                UserWarning,
                stacklevel=stacklevel,
            )
        if self.ut is not None:
            q = train_df[self.name].quantile([self.ut.range_q, 1.0 - self.ut.range_q])
            if q.iloc[1] <= q.iloc[0]:
                raise ValueError(
                    f"node {self.name!r}: the {self.ut.range_q:.0%} and "
                    f"{1 - self.ut.range_q:.0%} quantiles coincide at {q.iloc[0]}. "
                    "A continuous node needs a spread of values; a level index "
                    "needs OrdinalNode()."
                )
            self.ut.set_range(q.iloc[0], q.iloc[1])
        if self.input_scale is not None:
            self._freeze_input_scale(train_df[[self.name]])
        if marginal_init:
            theta = self.marginal_theta(train_df[self.name].to_numpy())
            if theta is not None:
                self.intercept.marginal_start(theta)
        self.calibrated.fill_(True)
        return self

    def _freeze_input_scale(self, column: pd.DataFrame) -> None:
        """Freeze the input scale from the one-column training frame.

        The statistics take the dtype and the device of the scale's buffers,
        so a float64 model freezes float64 statistics.
        """
        buf = next(self.input_scale.buffers())
        values = np.ascontiguousarray(column.to_numpy(dtype=np.float64))
        self.input_scale.set_stats(
            torch.tensor(values, dtype=buf.dtype, device=buf.device)
        )

    def log_prob(self, theta: Tensor, shift: Tensor, x: Tensor) -> Tensor:
        """Give ``log p(x | pa)`` per row as a tensor, from ``theta`` and ``shift``.

        This is the tensor-level term that the training loss differentiates,
        through ``row_log_prob``. ``CausalFlowDAG.log_prob`` sums these terms
        over the nodes per data-frame row and gives a numpy array.
        """
        if self.kind == "continuous":
            u0, ladj = self.ut.forward(theta, x)
            return logistic_log_prob(u0 + shift) + ladj
        return ordinal_log_prob(theta, shift, x)

    def sample(self, theta: Tensor, shift: Tensor, u: Tensor) -> Tensor:
        """Push the latent ``u`` forward to an observed value."""
        if self.kind == "continuous":
            return self.ut.inverse(theta, u - shift)
        return ordinal_sample(theta, shift, u)

    def abduct(self, theta: Tensor, shift: Tensor, x: Tensor, generator=None) -> Tensor:
        """Recover the latent: exact (continuous) or truncated-sampled (ordinal)."""
        if self.kind == "continuous":
            u0, _ = self.ut.forward(theta, x)
            return u0 + shift
        return ordinal_abduct(theta, shift, x, generator=generator)

    def marginal_theta(self, column: np.ndarray):
        r"""Give the node's marginal-start $\vartheta$, or ``None`` when there is none.

        Ordinal: the empirical class log-odds. Continuous: the transform's own
        marginal start over the same column (``None`` for spline/affine,
        nothing to set). Only a free intercept applies it.
        """
        if self.kind == "ordinal":
            counts = np.bincount(column.astype(np.int64), minlength=self.entry)
            return ordinal_marginal_init_theta(counts)
        return self.ut.marginal_init_theta(column)

    def theta_shift(
        self, values: dict[str, Tensor], reps: dict[str, Tensor], n: int
    ) -> tuple[Tensor, Tensor]:
        """Compute the transform parameters and the total shift of the node.

        The shifts add in ``order``, plain shifts first and VC last; shifts
        with the same ``order`` add in formula order. Each term reads its
        view of the batch ([`term_inputs`][]).

        Parameters
        ----------
        values : dict[str, Tensor]
            The raw columns, each shape ``(n,)``: the parents and the side
            columns, a centered VC's propensities (frozen from the training
            frame, injected live by the flow at query time).
        reps : dict[str, Tensor]
            The representation of each parent and the loaded sources.
        n : int
            Batch size.

        Returns
        -------
        tuple[Tensor, Tensor]
            The transform parameters, shape ``(n, P)``, and the total
            shift, shape ``(n,)``.
        """
        theta = self.intercept(self.term_inputs(self.intercept, values, reps), n)
        shift = torch.zeros(n, dtype=theta.dtype, device=theta.device)
        for m in sorted(self.shifts.values(), key=lambda m: m.order):
            shift = shift + m(self.term_inputs(m, values, reps))
        return theta, shift

    def ls_coefficients(self) -> dict[str, np.ndarray]:
        """Give the ``LS`` weights as ``{parent: array}``; empty without ``LS``."""
        return {
            parent: m.weight.detach().cpu().numpy().ravel().copy()
            for parent, m in self.shifts.items()
            if isinstance(m, LinearShiftModule)
        }

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        r"""Give every parameter of the node once, by its kind.

        An optimizer factory builds its parameter groups from this, for
        example weight decay on ``"networks"`` only.

        Returns
        -------
        dict[str, list[nn.Parameter]]
            ``"intercept"``: the free $\vartheta$ of a simple intercept.
            ``"linear"``: the ``LS`` weights and each ``VC``'s $\beta_0$.
            ``"networks"``: every network, the ``CI``, ``CS`` and $b_\Theta$
            of a ``VC``. Each term module gives its own through
            ``parameter_groups``.
        """
        groups = {"intercept": [], "linear": [], "networks": []}
        for m in self._list_term_modules():
            for role, params in m.parameter_groups().items():
                groups[role] += params
        return groups

    def _list_side_columns(self) -> list[str]:
        """Name the side columns of the node's terms, such as a propensity."""
        cols = [c for m in self._list_term_modules() for c in m._list_side_columns()]
        return list(dict.fromkeys(cols))

    def _list_fit_columns(self) -> tuple[str, ...]:
        """Name the columns a fit reads: own, parents, sources, side columns."""
        return (self.name, *self.parents, *self.context, *self._list_side_columns())

    def _check_side_columns(self, train_df: pd.DataFrame) -> None:
        """Check the side columns of every term in the training frame."""
        for m in self._list_term_modules():
            m._check_side_columns(self.name, train_df)

    def row_log_prob(
        self, values: dict[str, Tensor], reps: dict[str, Tensor] | None = None
    ) -> Tensor:
        """Give ``log p(x | pa)`` per row of already tensorized columns.

        ``values`` holds the node's column, its parents' columns, its sources
        and its side columns, each shape ``(n,)``. ``reps`` holds the
        representation of each parent and the loaded sources; ``None``
        computes them from ``values``.
        """
        if reps is None:
            reps = assemble_inputs(values, self._list_readers(), self._map_sources())
        theta, shift = self.theta_shift(values, reps, len(values[self.name]))
        return self.log_prob(theta, shift, values[self.name])

    @torch.no_grad()
    def nll(self, df: pd.DataFrame, *, batch_size: int | None = None) -> float:
        """Give the node's mean negative log-likelihood over the rows of ``df``.

        ``df`` holds the node's column, its parents' columns, its sources and
        its side columns (a centered VC's propensity). ``batch_size`` rows
        run at a time; ``None``, the default, runs all rows at once. The mean
        runs over the joined rows.
        """
        values = self.tensorize(df, self._list_fit_columns())
        return self._mean_nll(values, batch_size)

    def _mean_nll(self, values: dict[str, Tensor], batch_size: int | None) -> float:
        """Give the mean NLL over the rows of ``values``, in chunks of rows."""
        n = len(values[self.name])
        rows = map_chunks(lambda v, _: self.row_log_prob(v), values, n, batch_size)
        return float(-rows.mean())

    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        epochs: int,
        learning_rate: float | None = None,
        batch_size: int = 512,
        validation_data: pd.DataFrame | None = None,
        validation_split: float | None = None,
        verbose: int = 0,
        seed: int | None = None,
        marginal_init: bool = False,
        optimizer: torch.optim.Optimizer
        | Callable[[Node], torch.optim.Optimizer]
        | None = None,
        callbacks: Iterable[Callback] = (),
        num_workers: int = 0,
        prefetch_factor: int | None = None,
    ) -> Node:
        """Fit the node by maximum likelihood with one minibatch loop, Adam by default.

        The loss is the node's mean NLL plus its own ``VC`` penalties. The
        loop keeps the **final** weights, and a second ``fit`` call continues
        the training. The loop computes the validation NLL and prints the
        progress; learning-rate schedules, early stopping and best-weight
        restoration are the caller's, through ``optimizer`` and
        ``callbacks``; [`callbacks`][tramdag.callbacks] ships ``EarlyStopping``.
        The ``VC`` penalty never enters ``history["train"]``.

        ``node.history`` accumulates across fits: ``"train"`` and ``"val"``
        hold one mean NLL per epoch, ``"val_epoch"`` the train epoch each
        validation entry belongs to, ``"lr"`` the optimizer's rates per epoch
        as ``{group index: lr}``. ``"best_epoch"`` is the best epoch that an
        ``EarlyStopping`` of the last fit found, counted like ``"val_epoch"``;
        a fit without one removes it.

        Parameters
        ----------
        train_df : pd.DataFrame
            Training rows: the node's column, its parents' columns, its
            sources and the propensity column of a centered VC. Other
            columns are ignored.
        epochs : int
            Number of passes over the data. Required; there is no default.
        learning_rate : float, optional
            Adam step size of the default optimizer. The default (None) is
            1e-2. Exclusive with ``optimizer``.
        batch_size : int, optional
            Rows per gradient step and per chunk of the validation, by
            default 512. ``len(train_df)`` is one full-batch step per epoch.
        validation_data : pd.DataFrame | None, optional
            Validation rows, with the same columns as ``train_df``, by
            default None. When given (or split off), ``fit`` appends the
            validation NLL to ``node.history["val"]`` after every epoch;
            ``EarlyStopping`` reads it there. A centered ``VC`` reads its
            propensity column from this frame; the flow's ``fit`` puts the
            live propensity of the fitted treatment node there.
        validation_split : float | None, optional
            Keras' rule: the LAST fraction of ``train_df`` becomes the
            validation set, without shuffling, and only the remaining rows
            train and calibrate. Mutually exclusive with ``validation_data``.
        verbose : int, optional
            0 (default) is silent. ``N >= 1`` prints one line every ``N``
            epochs and on the final epoch: node, epoch counter, train NLL,
            validation NLL when validation is configured.
        seed : int | None, optional
            Seeds the minibatch shuffling with a private generator and the
            random draws of the networks (dropout) with a stream keyed on
            ``(seed, node name)``, by default None (torch's global RNG).
            ``CausalFlowDAG.fit`` and ``fit_jointly`` shuffle from the same
            generator, so with the same ``seed`` all three see the same row
            order in every epoch. ``Node(seed=)`` and
            ``CausalFlowDAG(seed=)`` seed the weight initialization.
        marginal_init : bool, optional
            Start a simple intercept at its column's marginal, by default
            ``False``. Applied only by the fit that calibrates the node. A
            spline or affine transform has no start and skips it.
        optimizer : torch.optim.Optimizer | callable | None, optional
            A torch optimizer over ``node.parameters()``, or a factory
            ``f(node) -> Optimizer`` (for example to split the parameters into
            groups). The default (None) is ``Adam(lr=1e-2)``.
        callbacks : Iterable[Callback], optional
            The callbacks of the fit, by default none. A
            [`Callback`][tramdag.callbacks.Callback] hooks all three points of
            the fit; its docstring is the contract.
        num_workers : int, optional
            Processes that load the sources of the batches, by default 0:
            the fit loads them itself. A ``torch.utils.data.DataLoader``
            runs them over the batches of the seeded shuffle, so the weights
            do not depend on it. It loads nothing for a fit without sources.
        prefetch_factor : int | None, optional
            Batches that each loading process loads ahead, by default None,
            the default of ``DataLoader``. It needs ``num_workers > 0``.

        Returns
        -------
        Node
            ``self``, fitted, in eval mode.

        Notes
        -----
        ``fit`` validates the frames before it calibrates, so a malformed frame
        cannot half-mutate the node. A batch of one row is skipped: batch norm
        needs two rows and one row gives no gradient.

        Every callback runs at each epoch end, so a stop does not skip a
        monitoring callback. The learning rate is read after the callbacks, so
        a scheduler's decision for this epoch shows. ``on_fit_end`` runs before
        the VC re-centering that ends the fit, so weights that a callback
        restores (such as ``EarlyStopping``) still take part in it.

        Raises
        ------
        ValueError
            If ``learning_rate`` and ``optimizer`` are both given, the
            validation arguments clash, a centered VC term's
            propensity column is missing or out of [0, 1], an ordinal value
            is not a level index, the
            node's calibration refuses the frame, or ``marginal_init`` meets
            a ``range_q=0`` Bernstein transform.
        KeyError
            If a frame lacks a column the node reads.
        """
        check_learning_rate(learning_rate, optimizer)
        train_df, validation_data = split_validation(
            train_df, validation_data, validation_split
        )
        self._check_side_columns(train_df)
        cols = self._list_fit_columns()
        values = self.tensorize(train_df, cols)
        val_values = (
            self.tensorize(validation_data, cols)
            if validation_data is not None
            else None
        )
        self._calibrate(train_df, marginal_init=marginal_init, stacklevel=3)
        opt = make_optimizer(self, optimizer, learning_rate)

        def validate():
            if val_values is None:
                return None
            with torch.no_grad():
                return {self.name: self._mean_nll(val_values, batch_size)}

        train_loop(
            self,
            self.name,
            [self],
            values,
            self._list_readers(),
            self._map_sources(),
            validate,
            opt,
            callbacks,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            seed=seed,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
        )
        return self

    def _finalize_shifts(self, values: dict[str, Tensor]) -> None:
        r"""Run the post-fit ``finalize`` of every shift term.

        A VC term re-splits $\beta_0$ and $b_\Theta$ so the head sums to zero
        over the train rows; the modelled function does not change.
        """
        reps = assemble_inputs(values, self._list_readers(), {})
        for m in self.shifts.values():
            m.finalize(self.term_inputs(m, values, reps))

    def fit_classical(
        self,
        train_df: pd.DataFrame,
        *,
        max_iter: int = 5000,
        history_size: int = 50,
    ) -> dict:
        """Fit a simple intercept with ``LS`` terms the classical way.

        The fit uses full batches, float64, and L-BFGS with a strong-Wolfe
        line search, then Newton steps on the exact Hessian. There are no
        minibatches, no schedule and no early stopping, so the fit is
        deterministic; the report says whether it reached the
        maximum-likelihood estimate. Any other term raises.
        ``docs/fitting.md`` says why.

        Parameters
        ----------
        train_df : pd.DataFrame
            Training rows: the node's column and its parents' columns.
        max_iter : int, optional
            Upper limit on L-BFGS iterations and Newton steps together, by
            default 5000.
        history_size : int, optional
            L-BFGS memory, by default 50.

        Returns
        -------
        dict
            A convergence report: ``converged``, ``stop_reason``, ``n_iter``,
            ``final_nll``, ``grad_norm``, ``decrement``, ``seconds``, and the
            fitted ``LS`` weights as ``coefficients``, ``{parent: array}``.

        Warns
        -----
        UserWarning
            If the report is not ``converged``, with its ``stop_reason`` and
            ``decrement``.

        Raises
        ------
        ValueError
            If a term is not classical: anything but the simple intercept and
            ``LS``, if an ordinal value is not a level index, or if the node's
            calibration refuses the frame.
        KeyError
            If the frame lacks a column the node reads.

        Notes
        -----
        L-BFGS stops when one iteration lowers the NLL by less than 1e-9.
        The coefficients are read while the node is float64.

        float64 is a transient compute mode: ``self.double()`` converts the
        parameters and the range buffers of the transform in one call, and the
        node returns to float32 afterwards, so the stored model and
        ``save``/``load`` stay float32.

        ``stop_reason`` is what ended the run: ``"tolerance"`` when L-BFGS and
        the Newton steps stopped on their own, ``"max_iter"`` when the
        iteration budget ran out, and ``"max_eval"`` when torch's evaluation
        budget (``max_iter * 5 // 4`` closure calls, line searches included)
        ran out first. ``n_iter`` counts the L-BFGS iterations and the Newton
        steps. ``tolerance_grad`` is 0, so the gradient never ends the run.
        Only a ``"tolerance"`` stop of L-BFGS gets the Newton steps.

        The Newton steps stop when the ``decrement`` is at most
        ``DECREMENT_TOL`` (1e-9), or when no step lowers the NLL.

        ``converged`` is ``stop_reason == "tolerance"``: a stall short of the
        optimum is not converged, because the Newton steps continue from it
        until they stop on their own or spend the budget. The fitting guide
        (docs/fitting.md) says why the decrement ends the fit and which
        directions do not move.
        """
        self._check_classical()
        self._calibrate(train_df, marginal_init=False, stacklevel=3)
        self.double()
        t0 = time.perf_counter()
        try:
            values = self.tensorize(train_df)
            self.train()
            n_iter, stop_reason = run_lbfgs(self, values, max_iter, history_size)
            if stop_reason == "tolerance":
                decrement, steps, settled = polish_with_newton(
                    self, values, max_iter - n_iter
                )
                n_iter += steps
                stop_reason = "tolerance" if settled else "max_iter"
            else:
                decrement = compute_newton_step(self, values)[1]
            self.zero_grad()
            loss = -self.row_log_prob(values).mean()
            loss.backward()
            final_nll = float(loss.detach())
            grad_norm = float(
                torch.nn.utils.get_total_norm(
                    [p.grad for p in self.parameters() if p.grad is not None]
                )
            )
            converged = stop_reason == "tolerance"
            coefs = self.ls_coefficients()
        finally:
            self.float()
        self.eval()

        if not converged:
            warnings.warn(
                f"fit_classical did not converge on node {self.name!r}: "
                f"stop_reason={stop_reason!r} after {n_iter} iterations, "
                f"decrement={decrement:.2e} (bound {DECREMENT_TOL}). Raise max_iter "
                "or read the report.",
                UserWarning,
                stacklevel=2,
            )
        return {
            "converged": converged,
            "stop_reason": stop_reason,
            "n_iter": n_iter,
            "final_nll": final_nll,
            "grad_norm": grad_norm,
            "decrement": decrement,
            "seconds": time.perf_counter() - t0,
            "coefficients": coefs,
        }

    def _check_classical(self) -> None:
        """Refuse a term the classical fit cannot take."""
        other = sorted({t.name for t in self.node_spec.terms if not t.classical})
        if other:
            raise ValueError(
                "fit_classical requires an all-`ls` spec, that is a simple "
                f"intercept and LS terms only; node {self.name!r} has {other} "
                "terms. Use fit() for flexible models."
            )

    def warm_start(self, train_df: pd.DataFrame) -> dict:
        r"""Start each ``VC`` $\beta_0$ at the classical linear treatment effect.

        An all-``LS`` twin of the node, a simple intercept plus one ``LS``
        term per parent, fits classically on ``train_df``. Each ``VC``
        $\beta_0$ takes the twin's coefficient of its treatment. A binary
        ordinal treatment takes the level-1-against-0 contrast ``w[1] - w[0]``,
        a continuous one its weight ``w[0]``. Call it before ``fit``; the twin
        ignores a centering column. The twin starts from seed 0, so the result
        does not depend on torch's global RNG.

        Parameters
        ----------
        train_df : pd.DataFrame
            Training rows: the node's column and its parents' columns.

        Returns
        -------
        dict
            The twin's [`fit_classical`][tramdag.nodes.Node.fit_classical]
            report.

        Raises
        ------
        ValueError
            If the node has no ``VC`` term.
        """
        vcs = [
            m for m in self.shifts.values() if isinstance(m, VaryingCoefficientModule)
        ]
        if not vcs:
            raise ValueError(f"node {self.name!r} has no VC term to warm-start")
        spec = copy.copy(self.node_spec)
        spec.terms = [Intercept(), *(LinearShift(p) for p in self.parents)]
        twin = Node(self.name, spec, self.schema, seed=0).to(
            next(self.parameters()).device
        )
        report = twin.fit_classical(train_df)
        with torch.no_grad():
            for m in vcs:
                w = report["coefficients"][m.key]
                m.beta0.fill_(float(w[1] - w[0] if m.t_is_ord else w[0]))
        return report

    def save(self, path: str | Path) -> None:
        """Write the node, its history and its provenance to a checkpoint.

        The file holds the node's name, spec, parent schema and weights, its
        training ``history``, and a ``meta`` block with the tramdag version,
        the save time and the device.

        Parameters
        ----------
        path : str | Path
            Target file. Parent directories are created when missing.

        Raises
        ------
        ValueError
            If the node reads sources or a parent with an ``input_scale``:
            its flow holds them, so save the flow.
        """
        scaled = list(self._map_scaled_parents())
        for what, names in (("sources", self.context), ("scaled parents", scaled)):
            if names:
                raise ValueError(
                    f"node {self.name!r} reads the {what} {list(names)}, which "
                    "its flow holds; save the flow with CausalFlowDAG.save"
                )
        write_checkpoint(
            path,
            {
                "name": self.name,
                "node_spec": spec_to_dict({self.name: self.node_spec})[self.name],
                "schema": self.schema,
                "state_dict": self.state_dict(),
                "history": self.history,
            },
            next(self.parameters()).device,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> Node:
        """Restore a node from a checkpoint written by [`save`][].

        The node's ``history`` and ``meta`` are refilled. The construction
        is seeded, so it leaves torch's global RNG state as it is.

        Parameters
        ----------
        path : str | Path
            Checkpoint file.
        device : str, optional
            Torch device to load onto, by default ``"cpu"``.

        Returns
        -------
        Node
            The restored node, in eval mode.
        """
        ckpt = torch.load(path, map_location=device, weights_only=False)
        name = ckpt["name"]
        spec = spec_from_dict({name: ckpt["node_spec"]})[name]
        node = cls(name, spec, ckpt["schema"], seed=0).to(device)
        node.load_state_dict(ckpt["state_dict"])
        node.history |= ckpt["history"]
        node.meta = ckpt["meta"]
        return node.eval()
