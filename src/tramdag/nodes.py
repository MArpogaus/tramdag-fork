"""The node model: one TRAM regression per variable, alone or in a flow.

[`Node`][tramdag.nodes.Node] bundles a variable's likelihood, intercept and
shift modules, and fits itself. It reads its inputs through the kinds of what
it reads, so a lone node and a node in a flow run the same code.
``CausalFlowDAG`` holds one node per variable, and the DAG lives in which
parents each node reads. The shared helpers (``tensorize``, the column checks
and the checkpoint writer) serve both the node and the flow.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import copy
import pickle
import time
import warnings
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from .callbacks import Callback
from .fitting import (
    DECREMENT_TOL,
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
from .modules import LinearShiftModule, NetInput, TermModule, VaryingCoefficientModule
from .spec import (
    ContinuousNode,
    Intercept,
    LinearShift,
    NodeSpec,
    OrdinalNode,
    encode,
    node_parents,
    spec_from_dict,
    spec_to_dict,
)
from .transforms import InputTransform

# %% global variables ------------------------------------------------------------------
__all__ = ["Node"]

UNSCALED_LIMIT = 10.0


# %% private functions -----------------------------------------------------------------
def _find_unscaled_parents(node: Node, df: pd.DataFrame) -> list[str]:
    """List the continuous parents a network reads raw while far from unit scale.

    A parent is listed when a network of the node reads it without an
    ``input_transform`` and its training column has a magnitude above
    ``UNSCALED_LIMIT``.
    """
    names = [
        c
        for m in node.modules()
        if isinstance(m, NetInput) and type(m.input_transform) is InputTransform
        for c in m.columns
        if isinstance(node.kinds[c], ContinuousNode)
    ]
    names = list(dict.fromkeys(names))
    return [p for p in names if np.abs(df[p].to_numpy()).max() > UNSCALED_LIMIT]


def _read_numeric_column(df: pd.DataFrame, c: str, ids: bool) -> np.ndarray:
    """Give the column ``c`` as a float64 array, or name it when it is not numeric."""
    try:
        return np.ascontiguousarray(df[c].to_numpy(dtype=float))
    except (TypeError, ValueError) as err:
        hint = "; give each row one fixed integer ID" if ids else ""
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
    df: pd.DataFrame, cols, kinds: dict[str, NodeSpec], dtype, device
) -> dict[str, Tensor]:
    """DataFrame columns -> one ``(n,)`` tensor each, in ``dtype`` on ``device``.

    ``kinds`` gives the kind of each column that has one. An ordinal column
    is checked to hold level indices first, any other column to hold finite
    values. A source column must hold non-negative integers that ``dtype``
    holds exactly, such as image IDs.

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
        kind = kinds.get(c)
        ids = kind is not None and not kind.tabular
        values = _read_numeric_column(df, c, ids)
        if isinstance(kind, OrdinalNode):
            check_level_values(c, values, kind.levels)
        elif not np.isfinite(values).all():
            raise ValueError(f"column {c!r} holds nan or inf values")
        out[c] = torch.tensor(values, dtype=dtype, device=device)
        if ids:
            _check_exact_ids(c, values, out[c])
    return out


def write_checkpoint(path: str | Path, payload: dict, device) -> None:
    """Save ``payload`` plus a ``meta`` block with ``torch.save``.

    ``meta`` holds the tramdag version, the save time and the device. The
    payload goes to a file next to ``path``, which then replaces ``path``,
    so a failed save leaves the file at ``path`` as it was. A symbolic link
    at ``path`` gets its target replaced.

    Raises
    ------
    ValueError
        If the spec does not pickle: an ``input_transform`` class, a source
        ``load`` or a network class defined in a function or a lambda
        (docs/networks.md).
    """
    from . import __version__

    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "tramdag_version": __version__,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
    }
    staging = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(payload | {"meta": meta}, staging)
        staging.replace(path)
    except (pickle.PicklingError, AttributeError) as err:
        raise ValueError(
            "the spec does not serialize: its classes and functions must be "
            "picklable; define each input_transform, source load and network "
            "at module level"
        ) from err
    finally:
        staging.unlink(missing_ok=True)


# %% public classes --------------------------------------------------------------------
class Node(nn.Module):
    r"""One TRAM regression of a variable on its parents, alone or in a flow.

    It is an intercept plus additive shift terms. The intercept produces the
    transform parameters $\vartheta$. The shift terms add up on the latent
    scale. The node kind lives in the spec: its ``make_likelihood`` builds
    the ``likelihood`` module that the node and the flow score and sample
    through. The node reads each parent and source through the ``encode``
    of its kind in ``kinds``, so it holds no kind branch.

    The node builds one module per shift term in formula order, so one
    seeded stream gives the same draws. Each shift names its own key: the
    parent, ``"a+b"`` for a joint CS (its sources follow the parents),
    the treatment for a VC. Two shifts with the same key raise. The
    ``module`` of the first term picks the intercept slot: the free
    theta_0, one joint net, or one net per parent summed in coefficient space.

    Parameters
    ----------
    name : str
        The node's column name.
    spec : NodeSpec
        Specification of the node.
    kinds : dict[str, NodeSpec]
        The kind of each parent and source the node reads, ``{name:
        NodeSpec}``; further entries are ignored. Each kind's ``encode``
        gives the tensor that a term reads and sizes the networks.
    seed : int | None, optional
        If given, seeds the weight initialization from ``(seed, name)``. The
        weights are then those of this node in ``CausalFlowDAG(spec,
        seed=seed)`` with the default ``init``. Construction does not change
        torch's global RNG state. Without a seed, the weights come from
        torch's global RNG. A lone node always uses torch's default init;
        ``init=`` exists on [`CausalFlowDAG`][tramdag.CausalFlowDAG] only.

    Attributes
    ----------
    kinds : dict[str, NodeSpec]
        The kind of each parent and source the node reads, in term order.
    history : dict
        The fit history, see [`fit`][tramdag.nodes.Node.fit]. ``"train"`` holds
        the mean train NLL per epoch.
    calibrated : Tensor
        Boolean buffer, set by the first fit's calibration and kept in the
        checkpoint. It is a buffer, not a Python bool, so the flag rides in the
        state dict and a loaded node does not recalibrate on its next fit.
    meta : dict
        The provenance that [`load`][tramdag.nodes.Node.load] fills.
    """

    def __init__(
        self,
        name: str,
        spec: NodeSpec,
        kinds: dict[str, NodeSpec],
        seed: int | None = None,
    ):
        super().__init__()
        with seeded(seed, name):
            self.name = name
            self.spec = spec
            self.kinds = {p: kinds[p] for p in node_parents(spec)}
            self.likelihood = spec.make_likelihood()
            intercept, *shifts = spec.terms
            self.intercept = intercept.module(
                intercept, self.kinds, self.likelihood.n_params
            )
            self.shifts = nn.ModuleDict()
            for term in shifts:
                m = term.module(term, self.kinds)
                if m.key in self.shifts:
                    raise ValueError(
                        f"node {name!r}: two shift terms have the key {m.key!r}; "
                        "give each one its own inputs or join them in one network"
                    )
                self.shifts[m.key] = m
        self.register_buffer("calibrated", torch.tensor(False))
        self.history: dict = {"train": [], "val": [], "val_epoch": [], "lr": []}
        self.meta: dict = {}

    @property
    def parents(self) -> tuple[str, ...]:
        """The parents of tabular kind, in term order: every parent but the sources."""
        return tuple(c for c, k in self.kinds.items() if k.tabular)

    @property
    def sources(self) -> dict[str, NodeSpec]:
        """The sources the node reads, by name, in term order."""
        return {c: k for c, k in self.kinds.items() if not k.tabular}

    @property
    def side_columns(self) -> dict[str, str]:
        """The side columns of the terms, such as a propensity, and their nodes."""
        modules = self._list_term_modules()
        return {c: t for m in modules for c, t in m.side_columns.items()}

    def _list_term_modules(self) -> tuple[TermModule, ...]:
        """Give the intercept module, then the shift modules in formula order."""
        return (self.intercept, *self.shifts.values())

    def _list_fit_columns(self) -> tuple[str, ...]:
        """Name the columns a fit reads: own, parents, sources, side columns."""
        return (self.name, *self.kinds, *self.side_columns)

    def inputs(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Give the node's view ``x`` of a batch of raw columns.

        ``x`` holds the ``encode`` of each kind whose column ``batch`` holds,
        a source loaded from its IDs, and each side column that ``batch``
        holds.
        """
        side = {c: batch[c] for c in self.side_columns if c in batch}
        return encode(self.kinds, batch) | side

    def forward(self, x: dict[str, Tensor], n: int) -> tuple[Tensor, Tensor]:
        """Compute the transform parameters and the total shift of the node.

        The shifts add in ``order``, plain shifts first and VC last; shifts
        with the same ``order`` add in formula order.

        Parameters
        ----------
        x : dict[str, Tensor]
            The encoded parents and sources, and the side columns, such as
            a centered VC's propensities ([`inputs`][]).
        n : int
            Batch size.

        Returns
        -------
        tuple[Tensor, Tensor]
            The transform parameters, shape ``(n, P)``, and the total
            shift, shape ``(n,)``.
        """
        theta = self.intercept(x, n)
        shift = torch.zeros(n, dtype=theta.dtype, device=theta.device)
        for m in sorted(self.shifts.values(), key=lambda m: m.order):
            shift = shift + m(x, n)
        return theta, shift

    def row_log_prob(
        self, batch: dict[str, Tensor], x: dict[str, Tensor] | None = None
    ) -> Tensor:
        """Give ``log p(x | pa)`` per row of already tensorized columns.

        ``batch`` holds the node's column and the raw columns it reads, each
        shape ``(n,)``. ``x`` is the node's view of the batch; ``None``
        computes it ([`inputs`][]).
        """
        x = self.inputs(batch) if x is None else x
        theta, shift = self(x, len(batch[self.name]))
        return self.likelihood.log_prob(theta, shift, batch[self.name])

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
        p = next(self.parameters())
        kinds = self.kinds | {self.name: self.spec}
        return tensorize(df, cols, kinds, p.dtype, p.device)

    def calibrate(self, train_df: pd.DataFrame, *, marginal_init: bool = False) -> Node:
        r"""Take the data-dependent state from the training rows, once.

        A continuous node maps its train ``range_q``/``1 - range_q`` quantiles
        (a transform option, set in ``transform_kwargs``, default 5%/95%;
        ``0.0`` is the min/max) onto the transform's pre-scaled domain. Each
        network then freezes the statistics of its ``input_transform`` from
        its tabular input over the training rows. A source never loads here.

        The first ``fit`` or ``fit_classical`` calls this when it has not run
        yet; a loaded node is already calibrated, and later fits on other rows
        reuse this state. Data on a new scale needs a new node.

        ``marginal_init`` additionally starts a simple intercept at the
        column's marginal: a Bernstein intercept at the Bernstein
        approximation of $\operatorname{logit} \hat F(y)$, an ordinal one at
        the marginal class log-odds; spline/affine intercepts and intercepts
        with parents are untouched. The start rides on this method's guard,
        so a second ``fit`` (the next phase of a schedule) continues training
        instead of discarding the intercept it just trained.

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

        Warns
        -----
        UserWarning
            If a network reads a continuous parent raw, with training values
            above ``UNSCALED_LIMIT`` in magnitude.

        Raises
        ------
        ValueError
            If the quantiles of a continuous node coincide, or an input
            transform meets a constant column.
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
        values = self.tensorize(train_df)
        raw = _find_unscaled_parents(self, train_df)
        if raw:
            warnings.warn(
                f"node {self.name!r}: a network term reads the continuous "
                f"parent(s) {raw!r} raw, with values above "
                f"{UNSCALED_LIMIT:g} in magnitude; give the term "
                "input_transform='Standardize', or scale the column before the "
                "fit, so the network sees inputs near unit scale",
                UserWarning,
                stacklevel=stacklevel,
            )
        self.likelihood.calibrate(train_df[self.name])
        x, n = self.inputs(values), len(train_df)
        for m in self._list_term_modules():
            m.calibrate(x, n)
        if marginal_init:
            theta = self.likelihood.marginal_init_theta(train_df[self.name])
            if theta is not None:
                self.intercept.marginal_start(theta)
        self.calibrated.fill_(True)
        return self

    def ls_coefficients(self) -> dict[str, np.ndarray]:
        """Give the ``LS`` weights as ``{parent: array}``; empty without ``LS``."""
        return {
            parent: m.weight.detach().cpu().numpy().ravel().copy()
            for parent, m in self.shifts.items()
            if isinstance(m, LinearShiftModule)
        }

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        r"""Give every parameter of the node once, by its role.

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

    def check_side_columns(self, train_df: pd.DataFrame) -> None:
        """Check the side columns of every term in the training frame.

        Raises
        ------
        ValueError
            If a centered ``VC`` lacks its propensity column, or the column
            holds a value outside ``[0, 1]``.
        """
        for m in self._list_term_modules():
            m.check_side_columns(self.name, train_df)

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
            Rows per gradient step, by default 512. ``len(train_df)`` is
            one full-batch step per epoch. A fit that reads a source also
            validates in chunks of this size.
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
            the fit loads them itself. One ``torch.utils.data.DataLoader``
            runs them over the batches of the seeded shuffle, and ``seed``
            seeds the processes. So a deterministic ``load`` gives the same
            weights for every ``num_workers``.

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
        self.check_side_columns(train_df)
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
                chunk = batch_size if self.sources else None
                return {self.name: self._mean_nll(val_values, chunk)}

        train_loop(
            self,
            self.name,
            [self],
            values,
            validate,
            opt,
            callbacks,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            seed=seed,
            num_workers=num_workers,
        )
        return self

    def finalize_shifts(self, values: dict[str, Tensor]) -> None:
        r"""Run the post-fit ``finalize`` of every shift term on the training rows.

        ``values`` holds the raw training columns. The sources do not load. A
        VC term re-splits $\beta_0$ and $b_\Theta$ so the head sums to zero
        over the train rows; the modelled function does not change.
        """
        tabular = {c: v for c, v in values.items() if c not in self.sources}
        x, n = self.inputs(tabular), len(values[self.name])
        for m in self.shifts.values():
            m.finalize(x, n)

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
        other = sorted({t.name for t in self.spec.terms if not t.classical})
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
        spec = copy.copy(self.spec)
        spec.terms = [Intercept(), *(LinearShift(p) for p in self.parents)]
        twin = Node(self.name, spec, self.kinds, seed=0).to(
            next(self.parameters()).device
        )
        report = twin.fit_classical(train_df)
        with torch.no_grad():
            for m in vcs:
                w = report["coefficients"][m.key]
                m.beta0.fill_(float(w[-1] - w[0] if len(w) > 1 else w[0]))
        return report

    def save(self, path: str | Path) -> None:
        """Write the node, its history and its provenance to a checkpoint.

        The file holds the node's name, spec, kinds and weights, its
        training ``history``, and a ``meta`` block with the tramdag version,
        the save time and the device. The kinds hold each parent's class and
        encoding options without its terms.

        Parameters
        ----------
        path : str | Path
            Target file. Parent directories are created when missing.

        Raises
        ------
        ValueError
            If the node reads a source: a source holds data that the flow
            reads, so save the flow. Also if the spec does not pickle
            ([`write_checkpoint`][]).
        """
        if self.sources:
            raise ValueError(
                f"node {self.name!r} reads {list(self.sources)}, sources that "
                "its flow holds; save the flow with CausalFlowDAG.save"
            )
        write_checkpoint(
            path,
            {
                "name": self.name,
                "spec": spec_to_dict({self.name: self.spec})[self.name],
                "kinds": {
                    p: {k: v for k, v in e.items() if k != "terms"}
                    for p, e in spec_to_dict(self.kinds).items()
                },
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
        spec = spec_from_dict({name: ckpt["spec"]})[name]
        node = cls(name, spec, spec_from_dict(ckpt["kinds"]), seed=0).to(device)
        node.load_state_dict(ckpt["state_dict"])
        node.history |= ckpt["history"]
        node.meta = ckpt["meta"]
        return node.eval()
