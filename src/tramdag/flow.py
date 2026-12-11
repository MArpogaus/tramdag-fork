"""CausalFlowDAG: a single triangular normalizing flow on a user-defined DAG.

The flow maps iid standard-logistic latents ``U`` to the observed variables ``X``
in topological order. ``sample``, ``abduct``, ``pmf`` and ``density`` answer the
observational, interventional (``do=``) and counterfactual queries; the read-outs
that only read fitted weights live in ``readouts.py``.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import copy
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from . import scores
from .fitting import FitMixin
from .modules import ShiftModule, TermModule, column_transforms
from .networks import MLP
from .nodes import (
    Node,
    check_columns,
    check_level_values,
    read_checkpoint,
    schema_entry,
    seeded,
    tensorize,
    write_checkpoint,
)
from .readouts import ReadoutsMixin
from .sources import SourceNode
from .spec import (
    NodeSpec,
    Term,
    node_parents,
    spec_from_dict,
    spec_to_dict,
    validate_and_sort,
)
from .transforms import (
    StandardLogistic,
    ordinal_pmf,
)

# %% global variables ------------------------------------------------------------------
__all__ = ["CausalFlowDAG"]


# %% private functions -----------------------------------------------------------------
def _init_linear(m: nn.Linear, init: str) -> None:
    """Keras' two initializers on one linear layer: ``glorot`` or ``normal``."""
    if init == "glorot":
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    else:
        nn.init.normal_(m.weight, std=0.05)
        if m.bias is not None:
            nn.init.normal_(m.bias, std=0.05)


def _load_source(name: str, source: SourceNode, x: Tensor, train: Tensor) -> Tensor:
    """Give ``source.load(x)`` for the source ``name``; ``train`` is unused.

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


def _resolve_source_parents(term: Term, sources: dict[str, SourceNode]) -> Term:
    """Give the term with its source parents moved into its context path.

    A term without source parents comes back as it is. Otherwise a copy
    keeps the other parents. The copy reads each source as ``context``, and
    the ``load`` of that source is the input transform of its column.
    The plain form of ``input_transform`` becomes one mapping entry per
    remaining parent.
    """
    read = tuple(p for p in term.parents if p in sources)
    if not read:
        return term
    out = copy.copy(term)
    out.parents = tuple(p for p in term.parents if p not in sources)
    out.context = read
    out.input_transform = column_transforms(term.input_transform, out.parents, {}) | {
        s: partial(_load_source, s, sources[s]) for s in read
    }
    return out


# %% public classes --------------------------------------------------------------------
class CausalFlowDAG(FitMixin, ReadoutsMixin, nn.Module):
    """A causal normalizing flow defined by a DAG specification.

    Parameters
    ----------
    spec : dict[str, NodeSpec | SourceNode]
        The DAG specification, ``{name: ContinuousNode | OrdinalNode}``, and
        the sources, ``{name: SourceNode}``, that the terms read.
    device : str, optional
        Torch device, by default ``"cpu"``.
    seed : int | None, optional
        If given, seeds the weight initialization. Each node draws its
        weights from a stream keyed on this seed and the node's name, so a
        node starts from the same weights in every spec that contains it.
        Construction does not change torch's global RNG state. Without a
        seed, the weights come from torch's global RNG. ``fit``,
        ``fit_jointly``, ``sample`` and ``abduct`` take their own ``seed=``.
    init : str, optional
        Weight initialization of the linear layers that tramdag builds:
        ``"torch"`` (default, ``nn.Linear``'s Kaiming-uniform),
        ``"glorot"`` (glorot-uniform weights, zero biases) or ``"normal"``
        (N(0, 0.05^2) weights and biases). The rule: a linear layer is
        re-drawn when its direct parent is an [`MLP`][tramdag.networks.MLP]
        or a term module. So the LS weight, every layer of an ``MLP`` (also
        an ``MLP`` inside a user network), ``CS(net=nn.Linear)`` and a user
        class that subclasses ``nn.Linear`` are re-drawn. Every other layer
        of a user network keeps its weights, so its pretrained weights
        survive. The ``nn.Linear`` of an additive CI sits in its
        ``ModuleList`` and keeps its weights too. A custom term's layers
        inside its own ``nn.Sequential`` or ``nn.ModuleList`` keep torch's
        init. A VC head's output layer stays zero either way. Stored in the
        checkpoint.
    zero_shift_networks : bool, optional
        Call ``zero_shift()`` of every shift term after ``init``, by default
        ``False``. A ``CS`` then calls ``zero_output()`` of its network, so
        each shift starts at 0; a user network without that method fails
        with an ``AttributeError``. It draws no random numbers, so the other
        weights stay those of the seed. A ``VC`` head starts at zero anyway.
        Not stored: a checkpoint holds the weights.

    Attributes
    ----------
    nodes : nn.ModuleDict
        One [`Node`][tramdag.nodes.Node] per variable, in topological order.
    order : list[str]
        The node names in topological order, without the sources.
    sources : dict[str, SourceNode]
        The sources of the spec, by name. Every query frame and
        ``sample(sources=)`` carries their columns.
    history : dict
        The nodes' fit histories, see
        [`history`][tramdag.flow.CausalFlowDAG.history].
    meta : dict
        The provenance that [`load`][tramdag.flow.CausalFlowDAG.load] fills.
    """

    def __init__(
        self,
        spec: dict[str, NodeSpec],
        device: str = "cpu",
        seed: int | None = None,
        init: str = "torch",
        zero_shift_networks: bool = False,
    ):
        super().__init__()
        if init not in ("torch", "glorot", "normal"):
            raise ValueError(
                f"init must be 'torch', 'glorot' or 'normal', got {init!r}"
            )
        self.spec = copy.deepcopy(spec)
        self.order = validate_and_sort(spec)
        self.sources = {n: e for n, e in self.spec.items() if e.kind == "source"}
        self.init = init
        self.nodes = nn.ModuleDict(
            {name: self._build_node(name, seed) for name in self.order}
        )
        if zero_shift_networks:
            for m in self.modules():
                if isinstance(m, ShiftModule):
                    m.zero_shift()
        self.meta: dict = {}
        self.to(device)

    def outcome(self) -> str:
        """Give the one node that no other node reads.

        Returns
        -------
        str
            The name of the only node without children.

        Raises
        ------
        ValueError
            If the DAG has more than one such node; the message names them.
        """
        parents = {p for node in self.spec.values() for p in node_parents(node)}
        sinks = sorted(set(self.order) - parents)
        if len(sinks) != 1:
            raise ValueError(f"outcome needs exactly one sink, the DAG has {sinks!r}")
        return sinks[0]

    def _build_schema(self, name: str) -> dict[str, str | int]:
        """Give a node's parent schema, ``{parent: "continuous" | n_levels}``.

        The sources have no entry: the network reads them as its context.
        """
        parents = [p for p in node_parents(self.spec[name]) if p not in self.sources]
        return {p: schema_entry(self.spec[p]) for p in parents}

    def _build_node(self, name: str, seed: int | None) -> Node:
        """Build and initialize one node from ``(seed, name)``.

        The node gets the resolved spec, whose terms read their sources
        through the context path. Without a seed the node draws from torch's
        global stream.
        """
        node_spec = copy.copy(self.spec[name])
        node_spec.terms = [
            _resolve_source_parents(t, self.sources) for t in node_spec.terms
        ]
        with seeded(seed, name):
            node = Node(name, node_spec, self._build_schema(name))
            if self.init != "torch":
                mods = dict(node.named_modules())
                for path, m in mods.items():
                    owner = mods[path.rpartition(".")[0]]
                    if isinstance(m, nn.Linear) and isinstance(
                        owner, (MLP, TermModule)
                    ):
                        _init_linear(m, self.init)
                for m in node.modules():
                    if isinstance(m, ShiftModule):
                        m.post_init()
        return node

    @property
    def device(self) -> torch.device:
        """Current device of the parameters, which ``.to()`` moves."""
        return next(self.parameters()).device

    @property
    def _dtype(self) -> torch.dtype:
        """Current model dtype: float32, unless the caller converts the flow.

        Every tensor built from a frame takes this dtype, so the read-outs work
        in either dtype without carrying a dtype argument.
        """
        return next(self.parameters()).dtype

    def _tensorize(
        self,
        df: pd.DataFrame,
        cols: list[str] | tuple[str, ...] | None = None,
        *,
        levels: bool = True,
    ) -> dict[str, Tensor]:
        """DataFrame columns -> one ``(n,)`` tensor each, in the model dtype.

        ``cols=None`` takes every node, in topological order, and then the
        sources. ``levels=False`` skips the ordinal level check, for a
        frame of *latents* whose columns carry node names but real values.

        Raises
        ------
        KeyError
            If the frame lacks one of the columns, by name. A spec/data
            mismatch would otherwise surface deep inside a tensor op.
        ValueError
            If an ordinal column is not a level index of its node. The
            one-hot encoding would otherwise truncate 1.5 to level 1 in
            silence, or fail inside ``one_hot`` without naming the node.
        """
        cols = [*self.order, *self.sources] if cols is None else cols
        ordinal = {n: nd.levels for n, nd in self.nodes.items() if nd.kind == "ordinal"}
        return tensorize(
            df,
            cols,
            ordinal if levels else {},
            self._dtype,
            self.device,
            tuple(self.sources),
        )

    def _to_frame(self, values: dict[str, Tensor], index=None) -> pd.DataFrame:
        """Tensors -> DataFrame; an ordinal column goes back as a level index."""
        out = {}
        for k, v in values.items():
            arr = v.cpu().numpy()
            out[k] = arr.astype(np.int64) if self.nodes[k].kind == "ordinal" else arr
        return pd.DataFrame(out, index=index)

    def _make_generator(self, seed: int | None) -> torch.Generator | None:
        """Give a seeded generator on this flow's device, or None for unseeded."""
        if seed is None:
            return None
        return torch.Generator(device=self.device).manual_seed(seed)

    def _find_node(self, name: str) -> Node:
        """Look a node up by name, with the same error everywhere."""
        if name not in self.nodes:
            raise KeyError(f"unknown node {name!r}")
        return self.nodes[name]

    def _check_do(self, do: dict[str, float]) -> None:
        """Refuse a source, an unknown node or an ordinal value off the levels."""
        for name, value in do.items():
            if name in self.sources:
                raise ValueError(
                    f"do cannot set the source {name!r}; change its column in "
                    "the sources frame instead"
                )
            if self._find_node(name).kind == "ordinal":
                check_level_values(name, [value], self.spec[name].levels)

    def _encode_features(self, values: dict[str, Tensor]) -> dict[str, Tensor]:
        return {
            name: self.nodes[name].encode(v)
            for name, v in values.items()
            if name in self.nodes
        }

    def _evaluate_theta_shift(
        self, nd: Node, feats: dict[str, Tensor], values: dict[str, Tensor], n: int
    ) -> tuple[Tensor, Tensor]:
        """Evaluate one node's transform parameters and shift.

        The side columns join here, so every query that reaches a node's
        parameters gets them. A query that composed the call itself would drop
        a centered term's propensity column by omission, which is the failure
        ``VaryingCoefficientModule`` has to catch at run time.

        ``feats`` is passed in rather than derived, because a caller looping
        over the nodes encodes the parents once for all of them.
        """
        return nd.theta_shift(feats | self._gather_side_columns(nd, values, n), n)

    def _gather_side_columns(
        self, nd: Node, values: dict[str, Tensor], n: int
    ) -> dict[str, Tensor]:
        """Give the node's side columns: frozen from ``values``, else live.

        Training frames carry them as ordinary columns; queries recompute
        them from the fitted flow (``TermModule._compute_live_side``).
        """
        out = {}
        for m in nd._list_term_modules():
            cols = m._list_side_columns()
            if all(c in values for c in cols):
                out.update({c: values[c] for c in cols})
            else:
                out.update(m._compute_live_side(self, values, n))
        return out

    def _list_query_side_columns(self, nd: Node) -> list[str]:
        """List the extra columns a query needs to recompute live side inputs.

        These are the columns beyond ``nd.parents``: the sources, and the
        parents and sources of the treatment nodes (which cannot be centered
        themselves, so one level is all there is).
        """
        cols = [p for m in nd._list_term_modules() for p in m._list_extra_columns(self)]
        return [c for c in dict.fromkeys(cols) if c not in nd.parents]

    @torch.no_grad()
    def _compute_propensity(
        self, nd: Node, values: dict[str, Tensor], n: int
    ) -> Tensor:
        r"""Give $P(\text{node} = 1 \mid \mathrm{pa})$ for a binary ordinal treatment.

        $P(x \le 0) = \sigma(\vartheta_0 - s)$, so the answer is
        $\sigma(s - \vartheta_0)$. Chained centering is refused by the spec, so
        a treatment node's side columns are its sources only.
        """
        theta, shift = self._evaluate_theta_shift(nd, nd.features(values), values, n)
        return torch.sigmoid(shift - theta[:, 0])

    def _evaluate_conditional(
        self, df: pd.DataFrame, node: str, do: dict[str, float] | None
    ) -> tuple[Node, Tensor, Tensor, int]:
        """Evaluate one node's conditional at the rows of ``df``.

        ``do`` overrides columns before the parents are read, which is what
        makes [`pmf`][] and [`density`][] interventional. Gives the node,
        its transform parameters, its shift and the row count.
        """
        nd = self._find_node(node)
        do = do or {}
        self._check_do(do)
        side = self._list_query_side_columns(nd)
        columns = list(nd.parents) + side
        for name in do:
            if name not in columns:
                raise ValueError(
                    f"do key {name!r} is not a parent of node {node!r}; "
                    f"its parents are {list(nd.parents)!r}"
                )
        df = df.assign(**do)
        n = len(df)
        values = self._tensorize(df, columns)
        theta, shift = self._evaluate_theta_shift(nd, nd.features(values), values, n)
        return nd, theta, shift, n

    def _calibrate(
        self,
        train_df: pd.DataFrame,
        *,
        marginal_init: bool = False,
        stacklevel: int = 3,
    ) -> CausalFlowDAG:
        """Calibrate every node on the training rows ([`Node.calibrate`][]).

        Warnings point ``stacklevel`` frames above the node's calibration, so
        the default 3 names this method's caller.

        The columns are checked for all nodes first. When a node refuses the
        frame, the nodes this call calibrated lose their flag again, so a
        corrected frame calibrates the whole flow anew.
        """
        check_columns(train_df, self.order)
        fresh = [nd for nd in self.nodes.values() if not bool(nd.calibrated)]
        try:
            for nd in fresh:
                nd._calibrate(
                    train_df, marginal_init=marginal_init, stacklevel=stacklevel
                )
        except ValueError:
            for nd in fresh:
                nd.calibrated.fill_(False)
            raise
        return self

    def _compute_node_log_prob(
        self,
        values: dict[str, Tensor],
        nodes: list[str] | None = None,
    ) -> dict[str, Tensor]:
        """Compute the per-node log-likelihood contributions.

        Parameters
        ----------
        values : dict[str, Tensor]
            Raw node values, keyed by node name, each shape ``(n,)``.
        nodes : list[str] | None, optional
            Restrict the computation to these nodes. A subset is exact
            because the per-node losses
            are independent. ``None`` (default) computes every node.

        Returns
        -------
        dict[str, Tensor]
            One log-likelihood tensor per node, each shape ``(n,)``.
        """
        feats = self._encode_features(values)
        n = next(iter(values.values())).shape[0]
        out = {}
        for name in self.order if nodes is None else nodes:
            nd = self.nodes[name]
            theta, shift = self._evaluate_theta_shift(nd, feats, values, n)
            out[name] = nd.log_prob(theta, shift, values[name])
        return out

    @torch.no_grad()
    def log_prob(
        self, df: pd.DataFrame, *, nodes: list[str] | None = None
    ) -> np.ndarray:
        """Compute the joint log-likelihood per row.

        Parameters
        ----------
        df : pd.DataFrame
            Observations, one column per node and per source.
        nodes : list[str] | None, optional
            Sum only these nodes' contributions. A subset is exact, because
            the per-node losses are independent: ``nodes=["Y"]`` is the
            conditional log-likelihood of ``Y`` given its parents, per row,
            in log space (safer than the log of [`pmf`][], which
            underflows in the tail). ``None`` (default) is the joint.

        Returns
        -------
        np.ndarray
            ``log p(x)`` per row, shape ``(n,)``.

        Raises
        ------
        ValueError
            If ``nodes`` is empty, or an ordinal value is not a level index.
        KeyError
            If ``nodes`` names an unknown node, or ``df`` lacks a column.
        """
        if nodes is not None and not nodes:
            raise ValueError("nodes=[] sums nothing; omit it for the joint")
        for name in nodes or ():
            self._find_node(name)
        per_node = self._compute_node_log_prob(self._tensorize(df), nodes)
        return torch.stack(list(per_node.values()), dim=0).sum(dim=0).cpu().numpy()

    @torch.no_grad()
    def nll(self, df: pd.DataFrame) -> dict[str, float]:
        """Compute the mean negative log-likelihood per node (a diagnostic).

        Parameters
        ----------
        df : pd.DataFrame
            Observations, one column per node and per source.

        Returns
        -------
        dict[str, float]
            The mean NLL, keyed by node name.
        """
        per_node = self._compute_node_log_prob(self._tensorize(df))
        return {k: float(-v.mean()) for k, v in per_node.items()}

    @torch.no_grad()
    def sample(
        self,
        n: int | None = None,
        *,
        do: dict[str, float] | None = None,
        u: pd.DataFrame | None = None,
        seed: int | None = None,
        sources: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Sample from the flow, with optional interventions.

        Parameters
        ----------
        n : int | None, optional
            Number of samples. Ignored if ``u`` or ``sources`` is given.
        do : dict[str, float] | None, optional
            Interventions, as ``{node: value}``. An intervened node is
            clamped and its parent dependence removed (graph mutilation).
        u : pd.DataFrame | None, optional
            Latent variables, as returned by [`abduct`][]. If given,
            they are pushed through the flow. With ``do``, this gives a
            counterfactual.
        seed : int | None, optional
            If given, seeds the latent draw. Ignored if ``u`` is given.
        sources : pd.DataFrame | None, optional
            Rows that hold the source columns, one draw per row. A flow with
            sources requires it. With ``u``, its index must equal the index
            of ``u``.

        Returns
        -------
        pd.DataFrame
            The samples, one column per node.

        Raises
        ------
        ValueError
            If ``n``, ``u`` and ``sources`` are all omitted, a flow with
            sources gets no ``sources``, the indexes of ``u`` and ``sources``
            differ, ``do`` names a source, or a ``do`` value of an ordinal
            node is not a level index.
        KeyError
            If ``sources`` lacks a source column.

        Notes
        -----
        Under ``do``, a centered VC re-derives ``t_do - e_hat(x)``, so the
        features of a node are never cached. With ``u`` given, the result takes
        the index of ``u``, so a counterfactual lines up with its factual row;
        with only ``sources`` given, the index of ``sources``. The draw holds
        the sources of each row fixed; the model guide (docs/model.md) says
        what that means.
        """
        do = do or {}
        self._check_do(do)
        n, index, values, u_vals = self._sample_inputs(n, u, seed, sources)
        for name in self.order:
            if name in do:
                values[name] = torch.full(
                    (n,), float(do[name]), dtype=self._dtype, device=self.device
                )
                continue
            nd = self.nodes[name]
            feats = nd.features(values)
            theta, shift = self._evaluate_theta_shift(nd, feats, values, n)
            values[name] = nd.sample(theta, shift, u_vals[name])
        return self._to_frame({name: values[name] for name in self.order}, index)

    def _sample_inputs(
        self,
        n: int | None,
        u: pd.DataFrame | None,
        seed: int | None,
        sources: pd.DataFrame | None,
    ) -> tuple[int, pd.Index | None, dict[str, Tensor], dict[str, Tensor]]:
        """Give the row count, the index, the source tensors and the latents.

        The rows are those of ``u``, else of ``sources``, else ``n`` fresh
        draws without an index.
        """
        if self.sources and sources is None:
            raise ValueError(
                f"this flow reads the sources {list(self.sources)}; "
                "pass sample(sources=<frame>)"
            )
        if u is not None and sources is not None and not u.index.equals(sources.index):
            raise ValueError("sample(): the index of sources must equal the index of u")
        rows = u if u is not None else sources
        if rows is not None:
            n = len(rows)
        elif n is None:
            raise ValueError("sample() needs n, u or sources")
        values = {} if sources is None else self._tensorize(sources, list(self.sources))
        if u is not None:
            return n, rows.index, values, self._tensorize(u, self.order, levels=False)
        gen = self._make_generator(seed)
        u_vals = {
            name: StandardLogistic.sample((n,), device=self.device, generator=gen)
            for name in self.order
        }
        return n, None if rows is None else rows.index, values, u_vals

    @torch.no_grad()
    def abduct(self, df: pd.DataFrame, *, seed: int | None = None) -> pd.DataFrame:
        r"""Recover the latent variables ``u`` from observations (the abduction step).

        A continuous node inverts exactly: $u = h(x) + s$. This is
        $\operatorname{logit} P(X \le x \mid \text{parents})$, an
        interventional quantity at the given parent values. For an
        ordinal node the latent is only interval-identified, so it is
        sampled from the standard logistic truncated to the observed
        level's interval.

        Parameters
        ----------
        df : pd.DataFrame
            Observations, one column per node and per source.
        seed : int | None, optional
            If given, seeds the truncated draw for the ordinal nodes.

        Returns
        -------
        pd.DataFrame
            The latents, one column per node, aligned with the rows of
            ``df``.
        """
        gen = self._make_generator(seed)
        values = self._tensorize(df)
        feats = self._encode_features(values)
        n = len(df)
        u = {}
        for name in self.order:
            nd = self.nodes[name]
            theta, shift = self._evaluate_theta_shift(nd, feats, values, n)
            u[name] = nd.abduct(theta, shift, values[name], generator=gen)
        return pd.DataFrame({k: v.cpu().numpy() for k, v in u.items()}, index=df.index)

    @torch.no_grad()
    def pmf(
        self, df: pd.DataFrame, node: str, *, do: dict[str, float] | None = None
    ) -> np.ndarray:
        """Give the class probabilities of an ordinal node in closed form.

        Parameters
        ----------
        df : pd.DataFrame
            Rows that supply the parent and source values of the node.
        node : str
            Name of the ordinal node.
        do : dict[str, float] | None, optional
            Parent values ``{parent: value}``, set in ``df`` before the node
            reads its parents. A key that is not a parent raises.

        Returns
        -------
        np.ndarray
            The class probabilities, shape ``(n, levels)``.

        Raises
        ------
        ValueError
            If ``node`` is continuous, or a ``do`` key is a node that is not
            a parent.
        KeyError
            If ``node`` or a ``do`` key is not a node.
        """
        if self._find_node(node).kind != "ordinal":
            raise ValueError(
                f"pmf() requires an ordinal node, {node!r} is continuous; use density()"
            )
        _, theta, shift, _ = self._evaluate_conditional(df, node, do)
        return ordinal_pmf(theta, shift).cpu().numpy()

    @torch.no_grad()
    def density(
        self,
        df: pd.DataFrame,
        node: str,
        grid,
        *,
        do: dict[str, float] | None = None,
    ) -> np.ndarray:
        r"""Give the analytic conditional density of a continuous node on a grid.

        The continuous counterpart of [`pmf`][]: for every row of ``df``
        the density $p(\text{node} = g \mid \mathrm{pa})$ at each grid value $g$, in
        closed form from the transform, with no sampling. The evaluation takes one
        (row, grid value) pair per entry: the rows repeat and the grid tiles.

        Parameters
        ----------
        df : pd.DataFrame
            Rows that supply the parent and source values of the node.
        node : str
            Name of the continuous node.
        grid : array-like
            Values of ``node`` at which to evaluate the density, shape ``(m,)``.
        do : dict[str, float] | None, optional
            Parent values ``{parent: value}``, set in ``df`` before the node
            reads its parents. A key that is not a parent raises.

        Returns
        -------
        np.ndarray
            The densities, shape ``(n, m)``.

        Raises
        ------
        ValueError
            If ``node`` is ordinal (use ``pmf``), or a ``do`` key is a node
            that is not a parent.
        KeyError
            If ``node`` or a ``do`` key is not a node.
        """
        if self._find_node(node).kind != "continuous":
            raise ValueError(
                f"density() requires a continuous node, {node!r} is ordinal; use pmf()"
            )
        nd, theta, shift, n = self._evaluate_conditional(df, node, do)
        y = torch.tensor(np.array(grid), dtype=self._dtype, device=self.device)
        m = y.numel()
        log_p = nd.log_prob(
            theta.repeat_interleave(m, 0), shift.repeat_interleave(m), y.repeat(n)
        )
        return log_p.exp().view(n, m).cpu().numpy()

    @torch.no_grad()
    def scores(self, df: pd.DataFrame, node: str) -> pd.DataFrame:
        r"""Give the scores $\psi_i = \partial \ell_i / \partial \beta$.

        The method form of [`node_scores`][tramdag.scores.node_scores], which
        documents the arguments and the column naming.
        """
        return scores.node_scores(self, df, node)

    @torch.no_grad()
    def effect_modifier_scan(
        self,
        df: pd.DataFrame,
        node: str,
        *,
        t: str,
        candidates: list[str] | None = None,
        column: str | None = None,
    ) -> pd.DataFrame:
        """Rank candidate effect modifiers with a fluctuation scan.

        The method form of
        [`effect_modifier_scan`][tramdag.scores.effect_modifier_scan], which
        documents the method, the arguments and the result columns.
        """
        return scores.effect_modifier_scan(
            self, df, node, t=t, candidates=candidates, column=column
        )

    def save(self, path: str | Path) -> None:
        """Write the model, its history and its provenance to a checkpoint.

        The file holds the spec and the weights, the nodes' training
        ``history``, and a ``meta`` block with the tramdag version, the save
        time and the device.

        Parameters
        ----------
        path : str | Path
            Target file. Parent directories are created when missing.
        """
        write_checkpoint(
            path,
            {
                "spec": spec_to_dict(self.spec),
                "init": self.init,
                "state_dict": self.state_dict(),
                "history": {n: nd.history for n, nd in self.nodes.items()},
            },
            self.device,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> CausalFlowDAG:
        """Restore a model from a checkpoint.

        The nodes' ``history`` and ``flow.meta`` are refilled.

        Parameters
        ----------
        path : str | Path
            Checkpoint file written by [`save`][].
        device : str, optional
            Torch device to load onto, by default ``"cpu"``.

        Returns
        -------
        CausalFlowDAG
            The restored model, in eval mode.
        """

        def build(ckpt: dict) -> CausalFlowDAG:
            spec = spec_from_dict(ckpt["spec"])
            return cls(spec, device=device, init=ckpt["init"])

        flow, ckpt = read_checkpoint(path, device, build)
        for name, history in ckpt["history"].items():
            flow.nodes[name].history = history
        flow.eval()
        return flow
