"""The node model: one TRAM regression per variable, alone or in a flow.

`Node` bundles a variable's intercept (transform parameters), monotone
transform and shift modules, and fits itself; `CausalFlowDAG` holds one per
node and the DAG lives in which parents each node reads. ``scores.py``, the
read-outs and the tests read ``kind``, ``parents``, ``context``, ``shifts``,
``intercept``, ``ut``, ``net_input`` and ``theta_shift`` by name.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import contextlib
import copy
import pickle
import warnings
import zlib
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from .fitting import NodeFitMixin
from .modules import LinearShiftModule, VaryingCoefficientModule, column_transforms
from .spec import (
    Intercept,
    LinearShift,
    NodeSpec,
    node_parents,
    spec_from_dict,
    spec_to_dict,
)
from .transforms import (
    StandardLogistic,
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
def _unscaled_parents(
    node_spec: NodeSpec, schema: dict[str, str | int], train_df: pd.DataFrame
) -> list[str]:
    """List the continuous parents a network reads raw while far from unit scale.

    A network term reads its parents (a ``VC`` its modifiers) through its own
    ``input_transform``. A parent is listed when a term reads it without a
    transform for that column and its training column has a magnitude above
    ``UNSCALED_LIMIT``.
    """
    names = {}
    for term in node_spec.terms:
        if not term.network_parents:
            continue
        done = column_transforms(term.input_transform, term.network_parents, schema)
        read = [
            p
            for p in term.network_parents
            if schema[p] == "continuous" and p not in done
        ]
        names.update(dict.fromkeys(read))
    return [p for p in names if np.abs(train_df[p].to_numpy()).max() > UNSCALED_LIMIT]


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

    ``meta`` holds the tramdag version, the save time and the device.

    Raises
    ------
    ValueError
        If the spec does not pickle: a callable ``input_transform`` pickles
        only as a module-level function or an instance of a module-level
        class (docs/networks.md).
    """
    from . import __version__

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "tramdag_version": __version__,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
    }
    try:
        torch.save(payload | {"meta": meta}, path)
    except (pickle.PicklingError, AttributeError) as err:
        raise ValueError(
            "the spec does not serialize: a callable input_transform "
            "must be picklable, a module-level function or an instance of a "
            "module-level class; use 'minmax'/'standardize', or define the "
            "callable at module level"
        ) from err


def load_weights(module: nn.Module, state_dict: dict) -> None:
    """Load a checkpoint's state dict into a freshly built module.

    A callable input transform's frozen train columns take the checkpoint's
    shape first; their buffer is empty until calibration.
    """
    for name, t in state_dict.items():
        if not name.endswith(".train_cols"):
            continue
        buf = module.get_buffer(name)
        if buf.shape != t.shape:
            mod_path, _, buf_name = name.rpartition(".")
            module.get_submodule(mod_path).register_buffer(
                buf_name, torch.empty_like(t)
            )
    module.load_state_dict(state_dict)


def read_checkpoint(
    path: str | Path, device, build: Callable[[dict], nn.Module]
) -> tuple[nn.Module, dict]:
    """Rebuild a model from a checkpoint that [`write_checkpoint`][] wrote.

    ``build(ckpt)`` constructs the model; the global RNG state stays as it
    is. The weights load and ``meta`` is set. The checkpoint comes back for
    the steps that differ by model.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    with torch.random.fork_rng(devices=[]):
        model = build(ckpt)
    load_weights(model, ckpt["state_dict"])
    model.meta = ckpt["meta"]
    return model, ckpt


@contextlib.contextmanager
def seeded(seed: int | None, name: str):
    """Draw the block's random numbers from a stream keyed on ``(seed, name)``.

    The block runs in ``torch.random.fork_rng``, so torch's global RNG state
    is the same after the block as before it. Without a seed the block draws
    from torch's global stream.
    """
    if seed is None:
        yield
        return
    with torch.random.fork_rng(devices=[]):
        key = [seed, zlib.crc32(name.encode())]
        state = np.random.SeedSequence(key).generate_state(1)[0]
        torch.default_generator.manual_seed(int(state))
        yield


# %% public classes --------------------------------------------------------------------
class Node(NodeFitMixin, nn.Module):
    r"""One TRAM regression of a variable on its parents, alone or in a flow.

    It is an intercept plus additive shift terms. The intercept produces the
    transform parameters $\vartheta$. The shift terms add up on the latent
    scale. The node-kind maths lives in the five methods ``log_prob``,
    ``sample``, ``abduct``, ``marginal_theta`` and ``encode``, in the module
    function ``encode`` and in the score derivative of ``scores``. The
    rest of the package reads ``kind`` or the schema entry to check, convert
    or display values.

    The node builds one module per shift term in formula order, because the
    draws of one seeded stream are pinned to it. Each shift names its own key: the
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
                self.levels = node_spec.levels
                n_params = node_spec.levels - 1
            self.encoding = schema_entry(node_spec)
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
        self.history: dict = {"train": []}
        self.meta: dict = {}

    def _term_modules(self) -> tuple[nn.Module, ...]:
        """Give the intercept module, then the shift modules in formula order."""
        return (self.intercept, *self.shifts.values())

    @property
    def context(self) -> tuple[str, ...]:
        """The sources that the node's terms read, in term order."""
        cols = [c for m in self._term_modules() for c in m.context]
        return tuple(dict.fromkeys(cols))

    def encode(self, values: Tensor) -> Tensor:
        """Encode this node's values for use as a parent feature.

        A continuous parent stays raw, shape ``(n, 1)``; an ordinal parent is
        one-hot encoded, shape ``(n, levels)``.
        """
        return encode(values, self.encoding)

    def features(self, values: dict[str, Tensor]) -> dict[str, Tensor]:
        """Encode this node's parents out of a raw tensor dict."""
        return {p: encode(values[p], self.schema[p]) for p in self.parents}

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
        entries = self.schema | {self.name: self.encoding}
        levels = {c: e for c, e in entries.items() if e != "continuous"}
        p = next(self.parameters())
        return tensorize(df, cols, levels, p.dtype, p.device, self.context)

    def calibrate(self, train_df: pd.DataFrame, *, marginal_init: bool = False) -> Node:
        r"""Take the data-dependent state from the training rows, once.

        Every term calibrates itself: the intercept term maps the node's
        train ``range_q``/``1 - range_q`` quantiles (a transform option, set in
        ``transform_kwargs``, default 5%/95%; ``0.0`` is the min/max) onto the
        transform's pre-scaled domain, and every term with an ``input_transform=``
        freezes the statistics of each transformed input (minmax lo/hi,
        standardize mean/std, a callable's frozen train column).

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
        """
        return self._calibrate(train_df, marginal_init=marginal_init, stacklevel=3)

    def _calibrate(
        self, train_df: pd.DataFrame, *, marginal_init: bool, stacklevel: int
    ) -> Node:
        """Calibrate once; warnings point ``stacklevel`` frames above this method."""
        if bool(self.calibrated):
            return self
        self.tensorize(train_df)
        unscaled = _unscaled_parents(self.node_spec, self.schema, train_df)
        if unscaled:
            warnings.warn(
                f"node {self.name!r}: a network term reads the continuous "
                f"parent(s) {unscaled!r} raw, with values above "
                f"{UNSCALED_LIMIT:g} in magnitude; pass the term "
                f"input_transform={{{unscaled[0]!r}: 'standardize'}}, one entry "
                "per parent, so the network sees inputs near unit scale",
                UserWarning,
                stacklevel=stacklevel,
            )
        self.intercept.calibrate_intercept(train_df, train_df[self.name], self.ut)
        for m in self.shifts.values():
            m.calibrate(train_df)
        if marginal_init:
            theta = self.marginal_theta(train_df[self.name].to_numpy())
            if theta is not None:
                self.intercept.marginal_start(theta)
        self.calibrated.fill_(True)
        return self

    def log_prob(self, theta: Tensor, shift: Tensor, x: Tensor) -> Tensor:
        """Give ``log p(x | pa)`` per row as a tensor, from ``theta`` and ``shift``.

        This is the tensor-level term that the training loss differentiates,
        through ``row_log_prob``. ``CausalFlowDAG.log_prob`` sums these terms
        over the nodes per data-frame row and gives a numpy array.
        """
        if self.kind == "continuous":
            u0, ladj = self.ut.forward(theta, x)
            return StandardLogistic.log_prob(u0 + shift) + ladj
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
            counts = np.bincount(column.astype(np.int64), minlength=self.levels)
            return ordinal_marginal_init_theta(counts)
        return self.ut.marginal_init_theta(column)

    def net_input(self, feats: dict[str, Tensor], parents, key: str) -> Tensor:
        """Concatenate parent features for one term's network.

        ``key`` names the term ("@I" for the intercept, the shift key
        otherwise); a term with an ``input_transform`` gets each of its
        transformed continuous parent columns mapped with the statistics
        frozen at calibration. Every parent input of a network goes through here,
        training and the read-outs (``varying_coefficients``,
        ``intercept_contributions``) alike, so the model seen at inference is
        the model that was fitted. The sources reach the network next to
        this tensor. Linear shifts and the VC treatment column are not
        network inputs and never pass through.
        """
        term = self.intercept if key == "@I" else self.shifts[key]
        tr = term.input_transform
        cols = []
        for p in parents:
            x = feats[p]
            if tr is not None and p in tr.cols:
                x = tr(x, p)
            cols.append(x)
        return torch.cat(cols, dim=1)

    def theta_shift(self, feats: dict[str, Tensor], n: int) -> tuple[Tensor, Tensor]:
        """Compute the transform parameters and the total shift of the node.

        The shifts add in ``order``, plain shifts first and VC last. The stable
        sort keeps the pinned order.

        Parameters
        ----------
        feats : dict[str, Tensor]
            Encoded parent features keyed by parent name, plus the terms'
            side columns: the raw sources, and a centered VC's
            propensities (frozen from the training frame, injected live by
            the flow at query time).
        n : int
            Batch size.

        Returns
        -------
        tuple[Tensor, Tensor]
            The transform parameters, shape ``(n, P)``, and the total
            shift, shape ``(n,)``.

        Raises
        ------
        RuntimeError
            If a centered VC term is evaluated without its propensity
            column in ``feats``.
        """
        theta = self.intercept.theta_value(self, feats, n)
        shift = torch.zeros(n, dtype=theta.dtype, device=theta.device)
        for m in sorted(self.shifts.values(), key=lambda m: m.order):
            shift = shift + m.shift_value(self, feats)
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
        for m in self._term_modules():
            for role, params in m.parameter_groups().items():
                groups[role] += params
        return groups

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
            If the node reads sources: its flow holds them, so save the flow.
        """
        if self.context:
            raise ValueError(
                f"node {self.name!r} reads the sources {list(self.context)}, which "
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

        The node's ``history`` and ``meta`` are refilled.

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

        def build(ckpt: dict) -> Node:
            name = ckpt["name"]
            spec = spec_from_dict({name: ckpt["node_spec"]})[name]
            return cls(name, spec, ckpt["schema"]).to(device)

        node, ckpt = read_checkpoint(path, device, build)
        node.history = ckpt["history"]
        return node.eval()
