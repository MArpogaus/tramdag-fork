"""CausalFlowDAG: a single triangular normalizing flow on a user-defined DAG.

The flow maps iid standard-logistic latents ``U`` to the observed variables ``X``
in topological order. ``sample``, ``abduct``, ``pmf`` and ``density`` answer the
observational, interventional (``do=``) and counterfactual queries; the read-outs
that only read fitted weights live in ``readouts.py``.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from .fitting import FitMixin, assemble_inputs, map_chunks, seeded
from .modules import LinearShiftModule
from .networks import MLP
from .nodes import (
    Node,
    check_columns,
    check_level_values,
    tensorize,
    write_checkpoint,
)
from .readouts import ReadoutsMixin
from .spec import (
    ContinuousNode,
    NodeSpec,
    OrdinalNode,
    SourceNode,
    Term,
    node_parents,
    spec_from_dict,
    spec_to_dict,
    validate_and_sort,
)
from .transforms import (
    ordinal_pmf,
    sample_logistic,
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


def _list_drawn_layers(node: Node) -> list[nn.Linear]:
    """List the linear layers that ``init=`` re-draws: every ``MLP``'s and ``LS``'s."""
    return [
        layer
        for m in node.modules()
        if isinstance(m, MLP | LinearShiftModule)
        for layer in m.modules()
        if isinstance(layer, nn.Linear)
    ]


def _resolve_source_parents(term: Term, sources: dict[str, SourceNode]) -> Term:
    """Give the term with its source parents moved into its context path.

    A term without source parents comes back as it is. Otherwise a copy
    keeps the other parents, and its ``context`` maps each source it reads
    to its ``SourceNode``.
    """
    read = [p for p in term.parents if p in sources]
    if not read:
        return term
    out = copy.copy(term)
    out.parents = tuple(p for p in term.parents if p not in sources)
    out.context = {s: sources[s] for s in read}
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
        (N(0, 0.05^2) weights and biases). It re-draws the layers of every
        [`MLP`][tramdag.networks.MLP], also of an ``MLP`` inside a user
        network, and the ``LS`` weight. Every other layer keeps torch's init
        or its pretrained weights. A VC head's output layer stays zero either
        way. Stored in the checkpoint.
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
        self.sources = {n: e for n, e in self.spec.items() if isinstance(e, SourceNode)}
        self.init = init
        self.nodes = nn.ModuleDict(
            {
                name: self._build_node(name, seed, zero_shift_networks)
                for name in self.order
            }
        )
        for nd in self.nodes.values():
            nd.parent_nodes = {p: self.nodes[p] for p in nd.parents}
        self._read_by_networks = {
            p for nd in self.nodes.values() for p in nd.network_parents
        }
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

    def _build_schema(self, name: str) -> dict[str, NodeSpec]:
        """Give a node's parent schema, ``{parent: NodeSpec}``.

        The sources have no entry: the network reads them as its context.
        """
        parents = [p for p in node_parents(self.spec[name]) if p not in self.sources]
        return {p: self.spec[p] for p in parents}

    def _build_node(
        self, name: str, seed: int | None, zero_shift_networks: bool
    ) -> Node:
        """Build and initialize one node from ``(seed, name)``.

        The node gets the resolved spec, whose terms read their sources
        through the context path. Without a seed the node draws from torch's
        global stream. With ``zero_shift_networks``, every shift starts at 0.
        """
        node_spec = copy.copy(self.spec[name])
        node_spec.terms = [
            _resolve_source_parents(t, self.sources) for t in node_spec.terms
        ]
        with seeded(seed, name):
            node = Node(name, node_spec, self._build_schema(name))
            if self.init != "torch":
                for layer in _list_drawn_layers(node):
                    _init_linear(layer, self.init)
                for m in node.shifts.values():
                    m.post_init()
        if zero_shift_networks:
            for m in node.shifts.values():
                m.zero_shift()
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
        self, df: pd.DataFrame, cols: list[str] | tuple[str, ...] | None = None
    ) -> dict[str, Tensor]:
        """DataFrame columns -> one ``(n,)`` tensor each, in the model dtype.

        ``cols=None`` takes every node, in topological order, and then the
        sources.

        Raises
        ------
        KeyError
            If the frame lacks one of the columns, by name.
        ValueError
            If an ordinal column is not a level index of its node.
        """
        cols = [*self.order, *self.sources] if cols is None else cols
        ordinal = {
            n: s.levels for n, s in self.spec.items() if isinstance(s, OrdinalNode)
        }
        return tensorize(
            df, cols, ordinal, self._dtype, self.device, tuple(self.sources)
        )

    def _to_frame(self, values: dict[str, Tensor], index=None) -> pd.DataFrame:
        """Tensors -> DataFrame; an ordinal column goes back as a level index."""
        out = {}
        for k, v in values.items():
            arr = v.cpu().numpy()
            out[k] = (
                arr.astype(np.int64)
                if isinstance(self.nodes[k].node_spec, OrdinalNode)
                else arr
            )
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
            nd = self._find_node(name)
            if isinstance(nd.node_spec, OrdinalNode):
                check_level_values(name, [value], nd.node_spec.levels)

    def _encode_transform(
        self, values: dict[str, Tensor], names: list[str] | tuple[str, ...]
    ) -> dict[str, Tensor]:
        """Give the network input of each named node and source.

        Each column is read once, however many nodes read it. A node that no
        network reads needs no network input and gets none.
        """
        readers = {
            c: self.nodes[c].encode_transform
            for c in names
            if c in self._read_by_networks
        }
        sources = {c: self.sources[c].encode for c in names if c in self.sources}
        return assemble_inputs(values, readers | sources)

    def _list_input_names(self, nodes: list[Node]) -> list[str]:
        """Name the columns that the networks of ``nodes`` read in a query.

        These are the parents, the sources, and the inputs of the live side
        columns ([`_list_query_columns`][]).
        """
        return list(
            dict.fromkeys(
                c for nd in nodes for c in (*nd.parents, *self._list_query_columns(nd))
            )
        )

    def _evaluate_theta_shift(
        self, nd: Node, values: dict[str, Tensor], reps: dict[str, Tensor], n: int
    ) -> tuple[Tensor, Tensor]:
        """Evaluate one node's transform parameters and shift.

        The side columns join ``values`` here. ``reps`` holds the network
        inputs, which a caller that loops over the nodes reads once for all
        of them.
        """
        values = values | self._gather_side_columns(nd, values, reps, n)
        return nd.theta_shift(values, reps, n)

    def _gather_side_columns(
        self, nd: Node, values: dict[str, Tensor], reps: dict[str, Tensor], n: int
    ) -> dict[str, Tensor]:
        """Give the node's side columns, frozen or live.

        Training frames carry the side columns as ordinary columns; queries
        recompute them from the fitted flow (``TermModule._compute_live_side``).
        """
        out = {}
        for m in nd._list_term_modules():
            cols = m._list_side_columns()
            if all(c in values for c in cols):
                out.update({c: values[c] for c in cols})
            else:
                out.update(m._compute_live_side(self, values, reps, n))
        return out

    def _list_query_columns(self, nd: Node) -> list[str]:
        """List the extra columns a query of the node needs.

        These are the columns beyond ``nd.parents``: the sources, and the
        parents and sources of the treatment nodes (which cannot be centered
        themselves, so one level is all there is).
        """
        extra = [
            p for m in nd._list_term_modules() for p in m._list_extra_columns(self)
        ]
        return [c for c in dict.fromkeys([*nd.context, *extra]) if c not in nd.parents]

    @torch.no_grad()
    def _compute_propensity(
        self, nd: Node, values: dict[str, Tensor], reps: dict[str, Tensor], n: int
    ) -> Tensor:
        r"""Give $P(\text{node} = 1 \mid \mathrm{pa})$ for a binary ordinal treatment.

        $P(x \le 0) = \sigma(\vartheta_0 - s)$, so the answer is
        $\sigma(s - \vartheta_0)$. The spec refuses chained centering, so a
        treatment node has no side column.
        """
        theta, shift = self._evaluate_theta_shift(nd, values, reps, n)
        return torch.sigmoid(shift - theta[:, 0])

    def _evaluate_conditional(
        self,
        df: pd.DataFrame,
        node: str,
        do: dict[str, float] | None,
        batch_size: int | None,
        then: Callable[[Tensor, Tensor], Tensor],
    ) -> Tensor:
        """Evaluate one node's conditional at the rows of ``df``, in chunks.

        ``do`` overrides columns before the parents are read, which is what
        makes [`pmf`][] and [`density`][] interventional. ``then`` maps the
        node's transform parameters and shift of a chunk to its rows of the
        result.
        """
        nd = self._find_node(node)
        do = do or {}
        self._check_do(do)
        side = self._list_query_columns(nd)
        columns = list(nd.parents) + side
        for name in do:
            if name not in columns:
                raise ValueError(
                    f"do key {name!r} is not a parent of node {node!r}; "
                    f"its parents are {list(nd.parents)!r}"
                )
        values = self._tensorize(df.assign(**do), columns)

        def compute_chunk(chunk: dict[str, Tensor], m: int) -> Tensor:
            reps = self._encode_transform(chunk, columns)
            return then(*self._evaluate_theta_shift(nd, chunk, reps, m))

        return map_chunks(compute_chunk, values, len(df), batch_size)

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
        batch_size: int | None = None,
    ) -> dict[str, Tensor]:
        """Compute the per-node log-likelihood contributions.

        Parameters
        ----------
        values : dict[str, Tensor]
            Raw node values, keyed by node name, each shape ``(n,)``.
        nodes : list[str] | None, optional
            Restrict the computation to these nodes. A subset is exact
            because the per-node losses are independent. ``None`` (default)
            computes every node.
        batch_size : int | None, optional
            Rows per chunk; ``None`` (default) runs all rows at once.

        Returns
        -------
        dict[str, Tensor]
            One log-likelihood tensor per node, each shape ``(n,)``.
        """
        nds = [self.nodes[name] for name in (self.order if nodes is None else nodes)]
        names = self._list_input_names(nds)

        def compute_chunk(chunk: dict[str, Tensor], m: int) -> dict[str, Tensor]:
            reps = self._encode_transform(chunk, names)
            out = {}
            for nd in nds:
                theta, shift = self._evaluate_theta_shift(nd, chunk, reps, m)
                out[nd.name] = nd.log_prob(theta, shift, chunk[nd.name])
            return out

        n = next(iter(values.values())).shape[0]
        return map_chunks(compute_chunk, values, n, batch_size)

    @torch.no_grad()
    def log_prob(
        self,
        df: pd.DataFrame,
        *,
        nodes: list[str] | None = None,
        batch_size: int | None = None,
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
        batch_size : int | None, optional
            Rows per chunk, so a source loads at most this many IDs at once.
            ``None``, the default, runs all rows at once. The rows of the
            result do not depend on it.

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
        per_node = self._compute_node_log_prob(self._tensorize(df), nodes, batch_size)
        return torch.stack(list(per_node.values()), dim=0).sum(dim=0).cpu().numpy()

    @torch.no_grad()
    def nll(
        self, df: pd.DataFrame, *, batch_size: int | None = None
    ) -> dict[str, float]:
        """Compute the mean negative log-likelihood per node (a diagnostic).

        Parameters
        ----------
        df : pd.DataFrame
            Observations, one column per node and per source.
        batch_size : int | None, optional
            As in [`log_prob`][]. The mean runs over the joined rows.

        Returns
        -------
        dict[str, float]
            The mean NLL, keyed by node name.
        """
        per_node = self._compute_node_log_prob(
            self._tensorize(df), batch_size=batch_size
        )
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
        batch_size: int | None = None,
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
        batch_size : int | None, optional
            As in [`log_prob`][]. The latents are drawn for all rows first,
            so a seeded draw does not depend on it.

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

        def compute_chunk(chunk: dict[str, Tensor], m: int) -> dict[str, Tensor]:
            values = {c: chunk[c] for c in self.sources}
            reps = self._encode_transform(values, list(self.sources))
            for name in self.order:
                nd = self.nodes[name]
                if name in do:
                    values[name] = torch.full(
                        (m,), float(do[name]), dtype=self._dtype, device=self.device
                    )
                else:
                    theta, shift = self._evaluate_theta_shift(nd, values, reps, m)
                    values[name] = nd.sample(theta, shift, chunk[name])
                if name in self._read_by_networks:
                    reps[name] = nd.encode_transform(values[name])
            return {name: values[name] for name in self.order}

        return self._to_frame(
            map_chunks(compute_chunk, values | u_vals, n, batch_size), index
        )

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
            u_vals = tensorize(u, self.order, {}, self._dtype, self.device)
            return n, rows.index, values, u_vals
        gen = self._make_generator(seed)
        u_vals = {
            name: sample_logistic((n,), device=self.device, generator=gen)
            for name in self.order
        }
        return n, None if rows is None else rows.index, values, u_vals

    @torch.no_grad()
    def abduct(
        self,
        df: pd.DataFrame,
        *,
        seed: int | None = None,
        batch_size: int | None = None,
    ) -> pd.DataFrame:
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
        batch_size : int | None, optional
            As in [`log_prob`][]. The truncated draw runs over all rows after
            the chunks, so a seeded draw does not depend on it.

        Returns
        -------
        pd.DataFrame
            The latents, one column per node, aligned with the rows of
            ``df``.
        """
        gen = self._make_generator(seed)
        values = self._tensorize(df)
        names = self._list_input_names(list(self.nodes.values()))

        def compute_chunk(chunk: dict[str, Tensor], m: int) -> dict[str, tuple]:
            reps = self._encode_transform(chunk, names)
            return {
                name: self._evaluate_theta_shift(self.nodes[name], chunk, reps, m)
                for name in self.order
            }

        conditionals = map_chunks(compute_chunk, values, len(df), batch_size)
        u = {}
        for name in self.order:
            theta, shift = conditionals[name]
            u[name] = self.nodes[name].abduct(theta, shift, values[name], generator=gen)
        return pd.DataFrame({k: v.cpu().numpy() for k, v in u.items()}, index=df.index)

    @torch.no_grad()
    def pmf(
        self,
        df: pd.DataFrame,
        node: str,
        *,
        do: dict[str, float] | None = None,
        batch_size: int | None = None,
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
        batch_size : int | None, optional
            As in [`log_prob`][].

        Returns
        -------
        np.ndarray
            The class probabilities, shape ``(n, levels)``.

        Raises
        ------
        TypeError
            If ``node`` is not ordinal (use ``density``).
        ValueError
            If a ``do`` key is a node that is not a parent.
        KeyError
            If ``node`` or a ``do`` key is not a node.
        """
        if not isinstance(self._find_node(node).node_spec, OrdinalNode):
            raise TypeError(
                f"pmf() requires an ordinal node, {node!r} is continuous; use density()"
            )
        return (
            self._evaluate_conditional(df, node, do, batch_size, ordinal_pmf)
            .cpu()
            .numpy()
        )

    @torch.no_grad()
    def density(
        self,
        df: pd.DataFrame,
        node: str,
        grid,
        *,
        do: dict[str, float] | None = None,
        batch_size: int | None = None,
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
        batch_size : int | None, optional
            As in [`log_prob`][]. A chunk also bounds the ``(rows, grid)``
            pairs that one evaluation holds.

        Returns
        -------
        np.ndarray
            The densities, shape ``(n, m)``.

        Raises
        ------
        TypeError
            If ``node`` is not continuous (use ``pmf``).
        ValueError
            If a ``do`` key is a node that is not a parent.
        KeyError
            If ``node`` or a ``do`` key is not a node.
        """
        nd = self._find_node(node)
        if not isinstance(nd.node_spec, ContinuousNode):
            raise TypeError(
                f"density() requires a continuous node, {node!r} is ordinal; use pmf()"
            )
        y = torch.tensor(np.array(grid), dtype=self._dtype, device=self.device)
        m = y.numel()

        def evaluate_on_grid(theta: Tensor, shift: Tensor) -> Tensor:
            n = len(theta)
            log_p = nd.log_prob(
                theta.repeat_interleave(m, 0), shift.repeat_interleave(m), y.repeat(n)
            )
            return log_p.exp().view(n, m)

        return (
            self._evaluate_conditional(df, node, do, batch_size, evaluate_on_grid)
            .cpu()
            .numpy()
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

        The nodes' ``history`` and ``flow.meta`` are refilled. The
        construction is seeded, so it leaves torch's global RNG state as it
        is.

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
        ckpt = torch.load(path, map_location=device, weights_only=False)
        flow = cls(spec_from_dict(ckpt["spec"]), device, seed=0, init=ckpt["init"])
        flow.load_state_dict(ckpt["state_dict"])
        for name, history in ckpt["history"].items():
            flow.nodes[name].history |= history
        flow.meta = ckpt["meta"]
        return flow.eval()
