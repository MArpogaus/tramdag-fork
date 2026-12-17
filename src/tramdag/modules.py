"""The term modules: one ``nn.Module`` per term, built from the term's spec class.

A module is constructed from its term and the kinds of what the node reads,
``module(term, kinds)`` (the intercept slot adds ``n_params``). ``kinds`` maps
each parent and source to its spec class, whose ``encode`` gives the tensor
that the term reads. This module imports nothing from [`spec`][tramdag.spec],
so ``spec`` can import it. Every module runs on ``(x, n)``: ``x`` maps each
column the node reads to its encoded tensor, and ``n`` is the row count. The
architecture guide holds the term contract (docs/architecture.md).

| Module | Network | Term |
|--------------------------|-------------------------------------------|------|
| `LinearShiftModule` | `Linear(n, 1, bias=False)` | `LS` |
| `ComplexShiftModule` | one network to 1 output | `CS` |
| `ComplexInterceptModule` | one network to `n_params` outputs | `I(...)` |
| `AdditiveInterceptModule` | one network per parent, outputs summed | additive `I` |
| `SimpleInterceptModule` | free parameter vector, no parent | `I()` |
| `VaryingCoefficientModule` | `beta0` + penalized network to 1 | `VC` |

A term builds each network as ``term.net(n_in, n_out, **term.net_kwargs)``,
by default a [`MLP`][tramdag.networks.MLP]. A [`NetInput`][] gives the
network its inputs, and [`run_network`][] checks the output shape.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

from collections.abc import Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from .transforms import InputTransform

if TYPE_CHECKING:
    import pandas as pd

    from .spec import NodeSpec, Term

# %% global variables ------------------------------------------------------------------
__all__ = [
    "AdditiveInterceptModule",
    "ComplexInterceptModule",
    "ComplexShiftModule",
    "LinearShiftModule",
    "NetInput",
    "SimpleInterceptModule",
    "TermModule",
    "VaryingCoefficientModule",
    "feat_width",
    "intercept_module",
    "run_network",
]


# %% public functions ------------------------------------------------------------------
def feat_width(kinds: dict[str, NodeSpec], columns: tuple[str, ...]) -> int:
    """Give the total width of the columns' ``encode``, probed on one value."""
    return sum(kinds[c].encode(torch.zeros(1)).shape[1] for c in columns)


def run_network(
    net: nn.Module, label: str, n_out: int, n: int, *inputs: Tensor
) -> Tensor:
    """Run a term's network on its inputs and check the output shape.

    ``label`` names the term in the error: the shift key, or ``"intercept"``.
    The output must be ``(n, n_out)``.

    Raises
    ------
    ValueError
        If the output shape is not ``(n, n_out)``.
    """
    out = net(*inputs)
    if tuple(out.shape) != (n, n_out):
        raise ValueError(
            f"term {label!r}: the network returned shape {tuple(out.shape)}; "
            f"{type(net).__name__} must return (n, {n_out})"
        )
    return out


def intercept_module(
    term: Term, kinds: dict[str, NodeSpec], n_params: int
) -> TermModule:
    """Construct the node's intercept module from its ``I`` term.

    One ``I`` term becomes one of three modules: the free theta without
    parents, one joint net over all parents, or one net per parent with the
    coefficient vectors summed (``allow_interaction=False``).
    """
    if not term.parents:
        return SimpleInterceptModule(term, kinds, n_params)
    if term.allow_interaction:
        return ComplexInterceptModule(term, kinds, n_params)
    return AdditiveInterceptModule(term, kinds, n_params)


# %% public classes --------------------------------------------------------------------
class NetInput(nn.Module):
    """What one network reads: its tabular columns, its sources, its transform.

    The tabular columns are the parents of kind ``tabular``, joined in
    written order into one ``(n, width)`` input. Without such parents the
    input has width 0. The term's ``input_transform`` acts on that input,
    column by column. The identity
    [`InputTransform`][tramdag.transforms.InputTransform] stands in when the
    term names none. The sources follow as one tensor each, in written
    order. A network is called as ``net(x, *sources)``.

    Parameters
    ----------
    term : Term
        The term, for its ``input_transform``.
    kinds : dict[str, NodeSpec]
        The kind of each parent.
    parents : tuple[str, ...]
        The parents that the network reads.
    """

    def __init__(
        self, term: Term, kinds: dict[str, NodeSpec], parents: tuple[str, ...]
    ):
        super().__init__()
        self.columns = tuple(p for p in parents if kinds[p].tabular)
        self.sources = tuple(p for p in parents if not kinds[p].tabular)
        self.width = feat_width(kinds, self.columns)
        self.input_transform = (term.input_transform or InputTransform)(self.width)
        self.register_buffer("empty", torch.zeros(0), persistent=False)

    def tabular(self, x: dict[str, Tensor], n: int) -> Tensor:
        """Give the tabular columns of ``x`` joined, shape ``(n, width)``.

        Without tabular columns the input is ``(n, 0)`` in the dtype and on the
        device of the model.
        """
        if self.columns:
            return torch.cat([x[c] for c in self.columns], dim=1)
        return self.empty.new_zeros((n, 0))

    def calibrate(self, x: dict[str, Tensor], n: int) -> None:
        """Freeze the statistics of the input transform from the training rows."""
        self.input_transform.calibrate(self.tabular(x, n))

    def forward(self, x: dict[str, Tensor], n: int) -> tuple[Tensor, ...]:
        """Give the network's inputs: the transformed tabular input, the sources."""
        return self.input_transform(self.tabular(x, n)), *(x[s] for s in self.sources)


class TermModule(nn.Module):
    """The base of the term modules: each hook but ``forward`` has a default.

    A subclass defines ``forward(x, n)``. It gives the intercept's transform
    parameters, shape ``(n, P)``, or a shift's contribution, shape ``(n,)``.
    ``key`` names a shift in its node: its tabular parents, then its sources,
    joined by ``+``. ``order`` sets the summing order of the shifts: a lower
    ``order`` adds first, and ``VC`` adds last. A side column is a frame
    column that the term reads beyond its parents, such as the propensity of
    a centered ``VC``. ``side_columns`` maps it to the node that gives its
    value in a query. A subclass overrides only the hooks that differ. Layers
    are built in a fixed order under fixed attribute names, so the state-dict
    paths and the seeded RNG stream stay bit-stable.

    Parameters
    ----------
    term : Term
        The term.
    kinds : dict[str, NodeSpec]
        The kind of each parent and source the node reads.
    """

    order = 0
    side_columns: MappingProxyType = MappingProxyType({})
    groups: Sequence[tuple[str, ...]] = ()

    def __init__(self, term: Term, kinds: dict[str, NodeSpec]):
        super().__init__()
        self.parents = tuple(term.parents)
        self.key = "+".join(sorted(self.parents, key=lambda p: not kinds[p].tabular))

    @property
    def ci_parents(self) -> list[str]:
        """The inputs of the intercept networks, in their flat order."""
        return [p for g in self.groups for p in g]

    def calibrate(self, x: dict[str, Tensor], n: int) -> None:
        """Freeze the statistics of each network input from the training rows."""
        for m in self.modules():
            if isinstance(m, NetInput):
                m.calibrate(x, n)

    def check_side_columns(self, node_name: str, df: pd.DataFrame) -> None:
        """Take nothing from the training frame."""

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Give the term's parameters by role; all of them are ``"networks"`` here.

        A term with a free intercept or an interpretable coefficient overrides
        this and gives those as ``"intercept"`` or ``"linear"``.
        """
        return {"networks": list(self.parameters())}

    def regularizer(self) -> Tensor | None:
        """Give the term's penalty on the total-likelihood scale, or ``None``."""
        return None

    def post_init(self) -> None:
        """Re-apply construction-time invariants after a global weight init."""

    def zero_shift(self) -> None:
        """Start the shift at 0; ``CausalFlowDAG(zero_shift_networks=True)`` calls it.

        A term without a network shift to zero does nothing.
        """

    def finalize(self, x: dict[str, Tensor], n: int) -> None:
        """Run the term's post-fit step on the training rows, without the sources."""

    def score_columns(self, x: dict[str, Tensor], n: int, dlds: Tensor) -> dict:
        """Give the per-observation score columns of this term's coefficients.

        ``dlds`` is the derivative of each row's log-likelihood with respect to
        the node's total shift, shape ``(n,)``. The result maps each column
        name to a numpy array of shape ``(n,)``; it is empty for a term with
        no interpretable coefficient (``CS``).
        """
        return {}

    def split_theta(self, x: dict[str, Tensor], n: int) -> list[Tensor]:
        """Give the transform parameters as one ``(n, P)`` part per network.

        The parts sum to the output of ``forward``. One network gives one part.
        """
        return [self(x, n)]

    def marginal_start(self, theta: Tensor) -> None:
        """Set the calibrated marginal start; only a free intercept has one."""


class SimpleInterceptModule(TermModule):
    """The free simple intercept: one theta vector, no parents.

    Parameters
    ----------
    term : Intercept
        The parentless intercept term.
    kinds : dict[str, NodeSpec]
        The kinds (unused: no parents to size).
    n_params : int
        Number of transform parameters.
    """

    def __init__(self, term: Term, kinds: dict[str, NodeSpec], n_params: int):
        super().__init__(term, kinds)
        self.theta = nn.Parameter(torch.zeros(n_params))

    def forward(self, x: dict[str, Tensor], n: int) -> Tensor:
        """Broadcast the free theta over a batch of ``n`` rows, shape ``(n, P)``."""
        return self.theta.unsqueeze(0).expand(n, -1)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Give the free theta as ``"intercept"``."""
        return {"intercept": [self.theta]}

    def marginal_start(self, theta: Tensor) -> None:
        """Start at the node's data marginal."""
        with torch.no_grad():
            self.theta.copy_(theta)


class ComplexInterceptModule(TermModule):
    """A single (possibly joint multi-parent) complex intercept net.

    Several parents given to one term feed a single network, so they interact.
    The term's ``net`` and ``net_kwargs`` build the network.

    Parameters
    ----------
    term : Intercept
        The intercept term, with at least one parent.
    kinds : dict[str, NodeSpec]
        The kind of each parent, for its feature width.
    n_params : int
        Number of transform parameters to produce.
    """

    def __init__(self, term: Term, kinds: dict[str, NodeSpec], n_params: int):
        super().__init__(term, kinds)
        self.n_params = n_params
        self.net_input = NetInput(term, kinds, self.parents)
        self.net = term.net(self.net_input.width, n_params, **term.net_kwargs)
        self.groups = [(*self.net_input.columns, *self.net_input.sources)]

    def forward(self, x: dict[str, Tensor], n: int) -> Tensor:
        """Run the one net over the joint parents and the sources."""
        return run_network(
            self.net, "intercept", self.n_params, n, *self.net_input(x, n)
        )


class AdditiveInterceptModule(TermModule):
    """``allow_interaction=False``: one net per parent, outputs summed.

    Each parent reshapes the transform independently, in unconstrained
    coefficient space.

    Parameters
    ----------
    term : Intercept
        The intercept term with ``allow_interaction=False`` and two or more
        parents.
    kinds : dict[str, NodeSpec]
        The kind of each parent, for its feature width.
    n_params : int
        Number of transform parameters to produce.
    """

    def __init__(self, term: Term, kinds: dict[str, NodeSpec], n_params: int):
        super().__init__(term, kinds)
        self.n_params = n_params
        self.groups = [(p,) for p in self.parents]
        self.net_inputs = nn.ModuleList(NetInput(term, kinds, g) for g in self.groups)
        self.nets = nn.ModuleList(
            term.net(i.width, n_params, **term.net_kwargs) for i in self.net_inputs
        )

    def forward(self, x: dict[str, Tensor], n: int) -> Tensor:
        """Sum the per-parent nets in coefficient space."""
        return sum(self.split_theta(x, n))

    def split_theta(self, x: dict[str, Tensor], n: int) -> list[Tensor]:
        """Give the output of each per-parent net, one part per parent."""
        return [
            run_network(net, "intercept", self.n_params, n, *inputs(x, n))
            for net, inputs in zip(self.nets, self.net_inputs, strict=True)
        ]


class LinearShiftModule(TermModule):
    r"""``LS``: one raw-unit coefficient per feature of the single parent, no bias.

    Keyed by the parent's name.

    Parameters
    ----------
    term : LinearShift
        The term, with its one parent.
    kinds : dict[str, NodeSpec]
        The kind of the parent, for its feature width.
    """

    def __init__(self, term: Term, kinds: dict[str, NodeSpec]):
        super().__init__(term, kinds)
        self.fc = nn.Linear(feat_width(kinds, self.parents), 1, bias=False)

    @property
    def weight(self) -> Tensor:
        """Tensor: the shift coefficients, shape ``(n_features,)``."""
        return self.fc.weight.squeeze(0)

    def forward(self, x: dict[str, Tensor], n: int) -> Tensor:
        """Give the encoded parent column times the weight."""
        return self.fc(x[self.parents[0]]).squeeze(-1)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Give the weight as ``"linear"``."""
        return {"linear": [self.fc.weight]}

    def score_columns(self, x: dict[str, Tensor], n: int, dlds: Tensor) -> dict:
        r"""One column per weight: the parent (continuous) or its one-hot levels.

        $\partial \ell_i / \partial \beta = (\partial \ell_i / \partial s_i)\, x_i$,
        analytic and exact.
        """
        (parent,) = self.parents
        psi = (dlds.unsqueeze(1) * x[parent]).cpu().numpy()
        if psi.shape[1] > 1:
            return {f"{parent}[{k}]": psi[:, k] for k in range(psi.shape[1])}
        return {self.key: psi[:, 0]}


class ComplexShiftModule(TermModule):
    """``CS``: an additive network shift ``g(x)`` over its parents and sources.

    One net over the joined tabular parents and the sources, keyed by the
    tabular parents and then the sources: ``'a'``, ``'a+b'`` or
    ``'a+img_id'``. The term's ``net`` and ``net_kwargs`` build the network.

    Parameters
    ----------
    term : ComplexShift
        The term, with its parents.
    kinds : dict[str, NodeSpec]
        The kind of each parent, for its feature width.
    """

    def __init__(self, term: Term, kinds: dict[str, NodeSpec]):
        super().__init__(term, kinds)
        self.net_input = NetInput(term, kinds, self.parents)
        self.net = term.net(self.net_input.width, 1, **term.net_kwargs)

    def forward(self, x: dict[str, Tensor], n: int) -> Tensor:
        """Give the net over this term's inputs."""
        return run_network(self.net, self.key, 1, n, *self.net_input(x, n)).squeeze(-1)

    def zero_shift(self) -> None:
        """Zero the network's output layer, so the shift starts at 0."""
        self.net.zero_output()


class VaryingCoefficientModule(TermModule):
    r"""``VC``: $\beta(\text{mod})\, x_t$ with $\beta(x) = \beta_0 + b_\Theta(x)$.

    The weights of $b_\Theta$ carry the L2 ``penalty``; $\beta_0$ is not
    penalized. The output layer starts at zero, so $\beta(x) = \beta_0$ at
    construction. Without modifiers there is no network and the term is
    ``LS(t)``. After the fit, ``finalize`` moves the training-mean of
    ``b_theta`` into ``beta0`` through the ``center`` buffer, a
    reparameterization that leaves the modelled function unchanged. Keyed by
    the treatment's name.

    Parameters
    ----------
    term : VaryingCoefficient
        The term: treatment first in ``parents``, then the modifiers.
    kinds : dict[str, NodeSpec]
        The kind of each parent, for the modifiers' feature widths.
    """

    order = 1

    def __init__(self, term: Term, kinds: dict[str, NodeSpec]):
        super().__init__(term, kinds)
        self.key = self.parents[0]
        self.mods = self.parents[1:]
        self.penalty = float(term.penalty)
        self.beta0 = nn.Parameter(torch.zeros(()))
        self.register_buffer("center", torch.zeros(()))
        self.net_input = self.net = None
        if self.mods:
            self.net_input = NetInput(term, kinds, self.mods)
            self.net = term.net(self.net_input.width, 1, **term.net_kwargs)
        self.propensity_col = term.propensity
        if term.propensity:
            self.side_columns = {term.propensity: self.key}
        self.post_init()

    def beta(self, x: dict[str, Tensor], n: int) -> Tensor:
        r"""Give the effect values $\beta(x)$ of the rows of ``x``, shape ``(n,)``."""
        if self.net is None:
            return (self.beta0 - self.center).expand(n)
        head = run_network(self.net, self.key, 1, n, *self.net_input(x, n))
        return self.beta0 + head.squeeze(-1) - self.center

    def forward(self, x: dict[str, Tensor], n: int) -> Tensor:
        r"""Give the shift $\beta(\text{modifiers})$ times the regressor, ``(n,)``."""
        return self.beta(x, n) * self.regressor(x).squeeze(-1)

    def regressor(self, x: dict[str, Tensor]) -> Tensor:
        r"""Give the ``(n, 1)`` column $\beta$ multiplies: the treatment, raw.

        The one-hot level-1 indicator for a binary ordinal treatment, the
        value itself for a continuous one; a centered term subtracts its
        propensity column (the regressor ``t - e_hat(x)`` of Robinson, 1988). It is
        also the score of ``beta0``, so ``score_columns`` reads it here.
        """
        t = x[self.key][:, -1:]
        if self.propensity_col:
            t = t - x[self.propensity_col].view(-1, 1)
        return t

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
    def finalize(self, x: dict[str, Tensor], n: int) -> None:
        """Re-split ``beta0`` and ``b_theta`` so ``b_theta`` has mean zero.

        The mean runs over the rows of ``x``. The removed constant moves into
        ``beta0``, so the modelled function does not change. Without
        modifiers this does nothing.
        """
        if self.net is None:
            return
        head = run_network(self.net, self.key, 1, n, *self.net_input(x, n))
        delta = (head.squeeze(-1) - self.center).mean()
        self.center += delta
        self.beta0 += delta

    def score_columns(self, x: dict[str, Tensor], n: int, dlds: Tensor) -> dict:
        r"""One column, keyed by the treatment: the ``beta0`` score.

        $\partial s / \partial \beta_0$ is the term's own ``regressor``, so
        forward and score share one definition by construction.
        """
        return {self.key: (dlds * self.regressor(x).squeeze(-1)).cpu().numpy()}

    def check_side_columns(self, node_name: str, df: pd.DataFrame) -> None:
        """Require the propensity column of a centered term, with probabilities.

        ``docs/varying-coefficients.md`` says how to compute the column out of
        fold.

        Raises
        ------
        ValueError
            If the column is missing or holds a value outside ``[0, 1]``.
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
