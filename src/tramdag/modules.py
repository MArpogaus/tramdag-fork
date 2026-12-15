"""The term modules: one ``nn.Module`` per term, built from the term's spec class.

A module is constructed from its term and the node's parent schema,
``module(term, schema)`` (the intercept slot adds ``n_params``). This module
imports nothing from [`spec`][tramdag.spec]: it reads the schema,
``{parent: "continuous" | n_levels}``, and a term's ``parents`` and options,
so ``spec`` can import it. The architecture guide holds the term contract
(docs/architecture.md).

| Module | Network | Term |
|--------------------------|-------------------------------------------|------|
| `LinearShiftModule` | `Linear(n, 1, bias=False)` | `LS` |
| `ComplexShiftModule` | one network to 1 output | `CS` |
| `ComplexInterceptModule` | one network to `n_params` outputs | `I(...)` |
| `AdditiveInterceptModule` | one network per parent, outputs summed | additive `I` |
| `SimpleInterceptModule` | free parameter vector, no parent | `I()` |
| `VaryingCoefficientModule` | `beta0` + penalized network to 1 | `VC` |

A term builds each network as ``term.net(n_in, n_out, **term.net_kwargs)``,
by default a [`MLP`][tramdag.networks.MLP], and runs it through
[`run_network`][], which checks the output shape.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    import pandas as pd

    from .sources import SourceNode
    from .spec import Term


# %% private functions -----------------------------------------------------------------
def _build_network(
    term: Term, schema: dict[str, str | int], parents: tuple[str, ...], n_out: int
) -> nn.Module:
    """Build the term's network over ``parents``, ``term.net(n_in, n_out, ...)``."""
    return term.net(feat_width(schema, parents), n_out, **term.net_kwargs)


# %% public functions ------------------------------------------------------------------
def load_source(name: str, source: SourceNode, x: Tensor) -> Tensor:
    """Give ``source.load(x)`` for the source ``name``, checked.

    ``x`` is the ID column, shape ``(n, 1)``.

    Raises
    ------
    ValueError
        If ``load`` fails, or does not return a tensor with one row for each
        row of ``x``, or returns a floating tensor in another dtype than ``x``.
    """
    label = f"source {name!r}: {type(source).__name__}.load"
    try:
        out = source.load(x)
    except Exception as err:
        raise ValueError(f"{label} failed on its IDs: {err!r}") from err
    if not (isinstance(out, Tensor) and out.shape[:1] == x.shape[:1]):
        got = tuple(out.shape) if isinstance(out, Tensor) else type(out).__name__
        raise ValueError(
            f"{label} must return a torch.Tensor with {len(x)} rows, got {got}"
        )
    if out.is_floating_point() and out.dtype != x.dtype:
        raise ValueError(
            f"{label} must return a floating tensor in the model dtype "
            f"{x.dtype}, got {out.dtype}"
        )
    return out


def column_transforms(
    value, cols: tuple[str, ...], schema: dict[str, str | int]
) -> dict[str, object]:
    """Give the transform of each continuous network input, in the order of ``cols``.

    ``value`` is a term's ``input_transform``: ``None``, one transform for
    every continuous input, or a mapping ``{input: transform}``. An ordinal
    input enters one-hot and gets none.
    """
    if value is None:
        return {}
    continuous = [c for c in cols if schema[c] == "continuous"]
    if isinstance(value, dict):
        return {c: value[c] for c in continuous if c in value}
    return dict.fromkeys(continuous, value)


def run_network(
    net: nn.Module, label: str, n_out: int, x: Tensor, *context: Tensor
) -> Tensor:
    """Run a term's network on ``x`` and the context, and check the output shape.

    ``label`` names the term in the error: the shift key, or ``"intercept"``.
    The output must be ``(n, n_out)``.

    Raises
    ------
    ValueError
        If the output shape is not ``(n, n_out)``.
    """
    out = net(x, *context)
    if tuple(out.shape) != (x.shape[0], n_out):
        raise ValueError(
            f"term {label!r}: the network returned shape {tuple(out.shape)}; "
            f"{type(net).__name__} must return (n, {n_out})"
        )
    return out


def feat_width(schema: dict[str, str | int], parents: tuple[str, ...]) -> int:
    """Total feature width of the parents (ordinal one-hot, continuous raw)."""
    return sum(1 if schema[p] == "continuous" else schema[p] for p in parents)


def intercept_module(
    term: Term, schema: dict[str, str | int], n_params: int
) -> InterceptModule:
    """Construct the node's intercept module from its ``I`` term.

    One ``I`` term becomes one of three modules: the free theta without
    parents and sources, one joint net over all inputs, or one net
    per parent with the coefficient vectors summed
    (``allow_interaction=False``).
    """
    if not term.parents and not term.context:
        return SimpleInterceptModule(term, schema, n_params)
    if term.allow_interaction:
        return ComplexInterceptModule(term, schema, n_params)
    return AdditiveInterceptModule(term, schema, n_params)


# %% private classes -------------------------------------------------------------------
class _InputTransform(nn.Module):
    """One term's frozen network-input transform, one method per column.

    ``set_stats`` freezes the statistics from the training rows once:
    ``"minmax"`` freezes per-column lo/hi, ``"standardize"`` mean/std, and a
    callable keeps the raw training column and is applied per batch as
    ``fn(x, train)``, so train statistics inside the callable are always the
    frozen training data, never the batch's. ``cols`` are the transformed
    columns in the term's column order. The buffers group the columns by
    method, in that order, and each method computes its statistics on its
    block of columns. ``methods`` names the method of each column and
    ``index`` its position in the block of its method.
    """

    def __init__(self, transforms: dict[str, object]):
        super().__init__()
        self.cols = tuple(transforms)
        self.methods = {
            c: "callable" if callable(v) else v for c, v in transforms.items()
        }
        self.fns = {c: v for c, v in transforms.items() if callable(v)}
        self.blocks = {
            m: [c for c in self.cols if self.methods[c] == m]
            for m in ("minmax", "standardize", "callable")
        }
        self.index = {c: self.blocks[self.methods[c]].index(c) for c in self.cols}
        if self.blocks["minmax"]:
            k = len(self.blocks["minmax"])
            self.register_buffer("lo", torch.zeros(k))
            self.register_buffer("hi", torch.ones(k))
        if self.blocks["standardize"]:
            k = len(self.blocks["standardize"])
            self.register_buffer("mean", torch.zeros(k))
            self.register_buffer("std", torch.ones(k))
        if self.blocks["callable"]:
            k = len(self.blocks["callable"])
            self.register_buffer("train_cols", torch.zeros(0, k))

    def set_stats(self, cols: Tensor) -> None:
        """Freeze the statistics from the raw ``(n_train, len(cols))`` train columns."""
        for method, names in self.blocks.items():
            if not names:
                continue
            block = cols[:, [self.cols.index(c) for c in names]]
            if method == "minmax":
                self.lo.copy_(block.min(0).values)
                self.hi.copy_(block.max(0).values)
            elif method == "standardize":
                self.mean.copy_(block.mean(0))
                self.std.copy_(block.std(0))
            else:
                self.train_cols = block

    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args) -> None:
        """Give the callable block the shape of the checkpoint, then load it."""
        key = prefix + "train_cols"
        if key in state_dict:
            self.train_cols = torch.empty_like(
                state_dict[key], dtype=self.train_cols.dtype
            )
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x: Tensor, col: str) -> Tensor:
        """Transform the column ``col``, shape ``(n, 1)``, by its method."""
        method = self.methods[col]
        i = self.index[col]
        if method == "minmax":
            return (x - self.lo[i]) / (self.hi[i] - self.lo[i])
        if method == "standardize":
            return (x - self.mean[i]) / self.std[i]
        return self.fns[col](x, self.train_cols[:, i : i + 1])


# %% public classes --------------------------------------------------------------------
class TermModule(nn.Module):
    """What every term module shares: input transform, calibration, side columns.

    ``context`` maps each source the term's network reads to its
    ``SourceNode``; none by default. ``raw_parents`` names the parents
    that the term reads outside its network, as raw or one-hot columns: the
    parent of an ``LS`` and the treatment of a ``VC``; none by default. A
    side column is a frame column that a term reads beyond its parents and
    sources, such as the propensity of a centered ``VC``. The side-column
    hooks give none by default.
    """

    context: Mapping[str, SourceNode] = MappingProxyType({})
    raw_parents: tuple[str, ...] = ()

    @property
    def input_transform(self):
        """The term's frozen network-input transform, or ``None``.

        A module's ``__init__`` registers one (``_attach_inputs``)
        when the term declares ``input_transform=`` over continuous network
        inputs; a plain class attribute would shadow the registered submodule.
        """
        return self._modules.get("_input_transform")

    def _attach_inputs(
        self, term: Term, schema: dict[str, str | int], parents: tuple[str, ...]
    ) -> None:
        """Set ``context`` and register the input transform of ``parents``.

        Ordinal one-hots pass through untransformed, so a term whose
        transformed inputs are all ordinal carries none.
        """
        self.context = dict(term.context)
        transforms = column_transforms(term.input_transform, parents, schema)
        if transforms:
            self.add_module("_input_transform", _InputTransform(transforms))

    def _gather_inputs(
        self, feats: dict, parents: tuple[str, ...]
    ) -> tuple[Tensor, list[Tensor]]:
        """Give a network's inputs: the joined parents ``x`` and the sources.

        ``feats`` holds the representation of each parent and the loaded
        sources, which the batch assembly builds once per batch. A parent
        column with an input transform goes through it, with the statistics
        frozen at calibration. Without parents ``x`` is ``(n, 0)``, in the
        dtype of the module's parameters, or in torch's default dtype for a
        module without one. Training and the read-outs read the network
        inputs here, so a query sees the model that was fitted.
        """
        tr = self.input_transform
        if parents:
            x = torch.cat(
                [
                    tr(feats[p], p) if tr is not None and p in tr.cols else feats[p]
                    for p in parents
                ],
                dim=1,
            )
        else:
            first = feats[next(iter(self.context))]
            dtype = next(self.parameters(), torch.empty(0)).dtype
            x = torch.zeros((len(first), 0), dtype=dtype, device=first.device)
        return x, [feats[c] for c in self.context]

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Give the term's parameters by role; all of them are ``"networks"`` here.

        A term with a free intercept or an interpretable coefficient overrides
        this and gives those as ``"intercept"`` or ``"linear"``.
        """
        return {"networks": list(self.parameters())}

    def calibrate(self, train_df: pd.DataFrame) -> None:
        """Freeze this term's data-dependent state: the input-transform stats.

        The statistics take the dtype and the device of the transform's
        buffers, so a float64 model freezes float64 statistics.
        ``Node._calibrate`` calls this once per term; a term without
        an ``input_transform`` has nothing to freeze.
        """
        tr = self.input_transform
        if tr is None:
            return
        buf = next(tr.buffers())
        cols = np.ascontiguousarray(train_df[list(tr.cols)].to_numpy(dtype=np.float64))
        tr.set_stats(torch.tensor(cols, dtype=buf.dtype, device=buf.device))

    def _list_side_columns(self) -> tuple[str, ...]:
        """Name the side columns of this term.

        Training reads them from ``train_df`` like any other column, so the
        validation split and the minibatch slicing come for free.
        """
        return ()

    def _check_side_columns(self, node_name: str, df: pd.DataFrame) -> None:
        """Check the side columns of this term in the training frame."""

    def _compute_live_side(self, flow, values: dict, reps: dict, n: int) -> dict:
        """Recompute the side columns from the fitted flow, at query time."""
        return {}

    def _list_extra_columns(self, flow) -> list[str]:
        """List the columns a query needs to recompute the side columns."""
        return []


class ShiftModule(TermModule, ABC):
    """A shift term's behavior hooks, on top of its network.

    A subclass's ``__init__(term, schema)`` calls ``super().__init__(term)``,
    which sets ``parents``, and builds the network from the term's options and
    the parents' widths in the schema. Layers are built in a fixed order under
    fixed attribute names, so state-dict paths and the seeded RNG stream stay
    bit-stable.

    ``order`` sets the summing order of the shifts: a lower ``order`` adds
    first, and ``VC`` adds last.
    """

    order = 0

    def __init__(self, term: Term):
        super().__init__()
        self.parents = tuple(term.parents)
        self.raw_parents = tuple(
            p for p in term.parents if p not in term.network_parents
        )

    @property
    def key(self) -> str:
        """The node's ModuleDict key: the parents, then the sources, joined by +."""
        return "+".join((*self.parents, *self.context))

    @abstractmethod
    def forward(self, feats: dict) -> Tensor:
        """Give this term's contribution to the node's shift, shape ``(n,)``.

        ``feats`` is the term's view of a batch
        ([`Node.term_inputs`][tramdag.nodes.Node.term_inputs]): the
        representation of each parent and source, the raw encoding of each
        of ``raw_parents``, and this term's side columns (frozen from the data
        frame during training, injected live by the flow at query time).
        """

    def post_init(self) -> None:
        """Re-apply construction-time invariants after a global weight init."""

    def zero_shift(self) -> None:
        """Start the shift at 0; ``CausalFlowDAG(zero_shift_networks=True)`` calls it.

        A term without a network shift to zero does nothing.
        """

    def regularizer(self) -> Tensor | None:
        """Give the term's penalty on the total-likelihood scale, or ``None``."""
        return None

    def finalize(self, feats: dict) -> None:
        """Run the term's post-fit step (after the after-fit callbacks).

        ``feats`` holds the representation of the node's parents over the
        training rows, without the sources.
        """

    def score_columns(self, feats: dict, dlds) -> dict:
        """Give the per-observation score columns of this term's coefficients.

        ``dlds`` is the derivative of each row's log-likelihood with respect to
        the node's total shift, shape ``(n,)``. The result maps each column
        name to a numpy array of shape ``(n,)``; it is empty for a term with
        no interpretable coefficient (``CS``).
        """
        return {}


class InterceptModule(TermModule, ABC):
    """The intercept slot's behavior hooks, on top of its network.

    A node has exactly one intercept term (normalization guarantees
    ``node.terms[0]``); it produces the transform parameters ``theta``.
    ``groups`` carries the parent groups (empty for a simple intercept,
    one tuple for a joint net, one per parent for an additive one).
    [`intercept_module`][] picks the class for an ``I`` term; each class
    constructs from ``(term, schema, n_params)``.
    """

    groups: Sequence[tuple[str, ...]] = ()

    @property
    def ci_parents(self) -> list[str]:
        """The parents of the groups, in their flat order."""
        return [p for g in self.groups for p in g]

    @abstractmethod
    def forward(self, feats: dict, n: int) -> Tensor:
        """Give the transform parameters, shape ``(n, P)``."""

    def split_theta(self, feats: dict, n: int) -> list[Tensor]:
        """Give the transform parameters as one ``(n, P)`` part per network.

        The parts sum to the output of ``forward``. One network gives one part.
        """
        return [self(feats, n)]

    def marginal_start(self, theta: Tensor) -> None:
        """Set the calibrated marginal start; only a free intercept has one."""


class SimpleInterceptModule(InterceptModule):
    """The free simple intercept: one theta vector, no parents.

    Parameters
    ----------
    term : Intercept
        The parentless intercept term.
    schema : dict[str, str | int]
        The parent schema (unused: no parents to size).
    n_params : int
        Number of transform parameters.
    """

    def __init__(self, term: Term, schema: dict[str, str | int], n_params: int):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(n_params))

    def forward(self, feats: dict, n: int) -> Tensor:
        """Broadcast the free theta over a batch of ``n`` rows, shape ``(n, P)``."""
        return self.theta.unsqueeze(0).expand(n, -1)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Give the free theta as ``"intercept"``."""
        return {"intercept": [self.theta]}

    def marginal_start(self, theta: Tensor) -> None:
        """Start at the node's data marginal."""
        with torch.no_grad():
            self.theta.copy_(theta)


class ComplexInterceptModule(InterceptModule):
    """A single (possibly joint multi-parent) complex intercept net.

    Several parents given to one term feed a single network, so they interact.
    The term's ``net`` and ``net_kwargs`` build the network.

    Parameters
    ----------
    term : Intercept
        The intercept term, with at least one parent or source.
    schema : dict[str, str | int]
        The parent schema, ``{parent: "continuous" | n_levels}``, for the
        parents' feature widths.
    n_params : int
        Number of transform parameters to produce.
    """

    def __init__(self, term: Term, schema: dict[str, str | int], n_params: int):
        super().__init__()
        self.n_params = n_params
        self.net = _build_network(term, schema, term.parents, n_params)
        self.groups = [tuple(term.parents)]
        self._attach_inputs(term, schema, term.parents)

    def forward(self, feats: dict, n: int) -> Tensor:
        """Run the one net over the joint parent features and the sources."""
        x, context = self._gather_inputs(feats, self.ci_parents)
        return run_network(self.net, "intercept", self.n_params, x, *context)


class AdditiveInterceptModule(InterceptModule):
    """``allow_interaction=False``: one net per parent, outputs summed.

    Each parent reshapes the transform independently, in unconstrained
    coefficient space.

    Parameters
    ----------
    term : Intercept
        The intercept term with ``allow_interaction=False`` and two or more
        parents.
    schema : dict[str, str | int]
        The parent schema, ``{parent: "continuous" | n_levels}``, for the
        parents' feature widths.
    n_params : int
        Number of transform parameters to produce.
    """

    def __init__(self, term: Term, schema: dict[str, str | int], n_params: int):
        super().__init__()
        self.n_params = n_params
        self.groups = [(p,) for p in term.parents]
        self.nets = nn.ModuleList(
            _build_network(term, schema, grp, n_params) for grp in self.groups
        )
        self._attach_inputs(term, schema, term.parents)

    def forward(self, feats: dict, n: int) -> Tensor:
        """Sum the per-parent nets in coefficient space."""
        return sum(self.split_theta(feats, n))

    def split_theta(self, feats: dict, n: int) -> list[Tensor]:
        """Give the output of each per-parent net, one part per parent."""
        return [
            run_network(
                net, "intercept", self.n_params, self._gather_inputs(feats, grp)[0]
            )
            for net, grp in zip(self.nets, self.groups, strict=True)
        ]


class LinearShiftModule(ShiftModule):
    r"""``LS``: one raw-unit coefficient per feature of the single parent, no bias.

    Keyed by the parent's name.

    Parameters
    ----------
    term : LinearShift
        The term, with its one parent.
    schema : dict[str, str | int]
        The parent schema, for the parent's feature width.
    """

    def __init__(self, term: Term, schema: dict[str, str | int]):
        super().__init__(term)
        self.fc = nn.Linear(feat_width(schema, self.parents), 1, bias=False)
        self.parent_is_ord = schema[self.parents[0]] != "continuous"

    @property
    def weight(self) -> Tensor:
        """Tensor: the shift coefficients, shape ``(n_features,)``."""
        return self.fc.weight.squeeze(0)

    def forward(self, feats: dict) -> Tensor:
        """Give the raw parent column times the weight, with no input transform."""
        return self.fc(feats[self.parents[0]]).squeeze(-1)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Give the weight as ``"linear"``."""
        return {"linear": [self.fc.weight]}

    def score_columns(self, feats: dict, dlds) -> dict:
        r"""One column per weight: the parent (continuous) or its one-hot levels.

        $\partial \ell_i / \partial \beta = (\partial \ell_i / \partial s_i)\, x_i$,
        analytic and exact.
        """
        (parent,) = self.parents
        psi = (dlds.unsqueeze(1) * feats[parent]).cpu().numpy()
        if self.parent_is_ord:
            return {f"{parent}[{k}]": psi[:, k] for k in range(psi.shape[1])}
        return {self.key: psi[:, 0]}


class ComplexShiftModule(ShiftModule):
    """``CS``: an additive network shift ``g(x)`` over its parents and sources.

    One net over the concatenated parents and the sources, keyed by
    the parents and then the sources: ``'a'``, ``'a+b'`` or
    ``'a+img_id'``. The term's ``net`` and ``net_kwargs`` build the network.

    Parameters
    ----------
    term : ComplexShift
        The term, with its parents.
    schema : dict[str, str | int]
        The parent schema, ``{parent: "continuous" | n_levels}``, for the
        parents' feature widths.
    """

    def __init__(self, term: Term, schema: dict[str, str | int]):
        super().__init__(term)
        self.net = _build_network(term, schema, self.parents, 1)
        self._attach_inputs(term, schema, self.parents)

    def forward(self, feats: dict) -> Tensor:
        """Give the net over this term's (possibly input-transformed) inputs."""
        x, context = self._gather_inputs(feats, self.parents)
        return run_network(self.net, self.key, 1, x, *context).squeeze(-1)

    def zero_shift(self) -> None:
        """Zero the network's output layer, so the shift starts at 0."""
        self.net.zero_output()


class VaryingCoefficientModule(ShiftModule):
    r"""``VC``: $\beta(\text{mod})\, x_t$ with $\beta(x) = \beta_0 + b_\Theta(x)$.

    The weights of $b_\Theta$ carry the L2 ``penalty``; $\beta_0$ is not
    penalized. The output layer starts at zero, so $\beta(x) = \beta_0$ at construction.
    Without modifiers there is no network and the term is ``LS(t)``. After
    the fit, ``finalize`` moves the training-mean of ``b_theta`` into
    ``beta0`` through the ``center`` buffer, a reparameterization that leaves
    the modelled function unchanged. Keyed by the treatment's name.

    Parameters
    ----------
    term : VaryingCoefficient
        The term: treatment first in ``parents``, then the modifiers.
    schema : dict[str, str | int]
        The parent schema, for the modifiers' feature widths and the
        treatment's kind.
    """

    order = 1

    def __init__(self, term: Term, schema: dict[str, str | int]):
        super().__init__(term)
        t, mods = self.parents[0], self.parents[1:]
        self.penalty = float(term.penalty)
        self.beta0 = nn.Parameter(torch.zeros(()))
        self.register_buffer("center", torch.zeros(()))
        self.net = _build_network(term, schema, mods, 1) if mods else None
        self.mods = mods
        self.t_is_ord = schema[t] != "continuous"
        self.propensity_col = term.propensity
        self._attach_inputs(term, schema, mods)
        self.post_init()

    @property
    def key(self) -> str:
        """The node's ModuleDict key: the treatment."""
        return self.parents[0]

    def beta(self, mod_feats: Tensor | None, n: int) -> Tensor:
        r"""Give the effect values $\beta(x)$, shape ``(n,)``.

        ``mod_feats`` is ``None`` if, and only if, the term has no modifiers;
        ``n`` is the batch size, used in that case.
        """
        if self.net is None:
            return (self.beta0 - self.center).expand(n)
        head = run_network(self.net, self.key, 1, mod_feats).squeeze(-1)
        return self.beta0 + head - self.center

    def forward(self, feats: dict) -> Tensor:
        r"""Give the shift $\beta(\text{modifiers})$ times the regressor, ``(n,)``."""
        t = self.regressor(feats)
        return self.beta(self.gather_modifiers(feats), t.shape[0]) * t.squeeze(-1)

    def regressor(self, feats: dict) -> Tensor:
        r"""Give the ``(n, 1)`` column $\beta$ multiplies: the treatment, raw.

        The one-hot level-1 indicator for a binary ordinal treatment, the
        value itself for a continuous one; a centered term subtracts its
        propensity column (the regressor ``t - e_hat(x)`` of Robinson, 1988). It is
        also the score of ``beta0``, so ``score_columns`` reads it here.
        """
        t = feats[self.key][:, -1:] if self.t_is_ord else feats[self.key]
        if self.propensity_col:
            t = t - feats[self.propensity_col].view(-1, 1)
        return t

    def gather_modifiers(self, feats: dict) -> Tensor | None:
        """Give the network input of the modifiers, or ``None`` without modifiers."""
        return self._gather_inputs(feats, self.mods)[0] if self.mods else None

    def post_init(self) -> None:
        r"""Re-zero the head's output layer: $\beta(x) = \beta_0$ at start."""
        if self.net is not None:
            self.net.zero_output()

    def regularizer(self) -> Tensor | None:
        r"""Give the penalty $\lambda \lVert b_\Theta \rVert^2$ on the NLL scale.

        ``None`` without a head to shrink (no modifiers, or penalty 0).
        """
        if self.net is None or self.penalty == 0:
            return None
        return self.penalty * sum(p.pow(2).sum() for p in self.net.parameters())

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        r"""Give $\beta_0$ as ``"linear"`` and $b_\Theta$ as ``"networks"``."""
        nets = [] if self.net is None else list(self.net.parameters())
        return {"linear": [self.beta0], "networks": nets}

    @torch.no_grad()
    def finalize(self, feats: dict) -> None:
        """Re-split ``beta0`` and ``b_theta`` so ``b_theta`` has mean zero.

        The mean runs over the rows of ``feats``. The removed constant moves
        into ``beta0``, so the modelled function does not change. Without
        modifiers this does nothing.
        """
        if self.net is None:
            return
        head = run_network(self.net, self.key, 1, self.gather_modifiers(feats))
        delta = (head.squeeze(-1) - self.center).mean()
        self.center += delta
        self.beta0 += delta

    def score_columns(self, feats: dict, dlds) -> dict:
        r"""One column, keyed by the treatment: the ``beta0`` score.

        $\partial s / \partial \beta_0$ is the term's own ``regressor``, so forward
        and score share one definition by construction.
        """
        t = self.regressor(feats)
        return {self.key: (dlds * t.squeeze(-1)).cpu().numpy()}

    def _list_side_columns(self) -> tuple[str, ...]:
        """Name the propensity column a centered term reads from the frame."""
        return (self.propensity_col,) if self.propensity_col else ()

    def _check_side_columns(self, node_name: str, df: pd.DataFrame) -> None:
        """Require the propensity column of a centered term, with probabilities.

        ``docs/varying-coefficients.md`` says how to compute the column out of
        fold.
        """
        col = self.propensity_col
        if not col:
            return
        if col not in df.columns:
            raise ValueError(
                f"the centered VC on node {node_name!r} needs its "
                f"propensity column {col!r} in the training frame; "
                "compute P(t=1|pa_t) out of fold and merge it as a column"
            )
        values = df[col].to_numpy()
        if not ((values >= 0) & (values <= 1)).all():
            raise ValueError(
                f"column {col!r} (centered VC on node {node_name!r}) must "
                "hold probabilities in [0, 1]"
            )

    def _compute_live_side(self, flow, values: dict, reps: dict, n: int) -> dict:
        """Give the full-data propensity from the flow's own treatment node.

        Detached (no gradient reaches the treatment node from this node's
        loss) and derived from the current parent values, so
        ``do``-mutilated sampling centers with the intervened ``t``. Training
        uses the frozen column.
        """
        if not self.propensity_col:
            return {}
        p1 = flow._compute_propensity(flow.nodes[self.key], values, reps, n).detach()
        return {self.propensity_col: p1}

    def _list_extra_columns(self, flow) -> list[str]:
        """Give the treatment's parents and sources.

        A treatment cannot be centered itself, so one level is all there is.
        """
        if not self.propensity_col:
            return []
        treatment = flow.nodes[self.key]
        return [*treatment.parents, *treatment.context]
