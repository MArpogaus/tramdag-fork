"""Read-outs of a fitted flow: ``ReadoutsMixin``, composed into ``CausalFlowDAG``.

Coefficients (`ls_coefficients`), effect curves (`shift_curve`,
`varying_coefficients`), the intercept decomposition (`intercept_contributions`),
the meta-adjacency view (`to_matrix`), the classical design matrix
(`design_matrix`), the scores (`scores`) and the effect-modifier scan
(`effect_modifier_scan`).
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch

from .modules import VaryingCoefficientModule
from .scores import CRIT_5PCT, list_default_candidates, sup_bb_pvalue
from .spec import OrdinalNode, Term

# %% global variables ------------------------------------------------------------------
__all__ = ["ReadoutsMixin"]


# %% private functions -----------------------------------------------------------------
def _list_node_cells(term: Term, nodes: list[str]) -> list[tuple[str, str]]:
    """Give the term's cells of modelled nodes as ``(parent, tag)``.

    A joint term over several nodes tags its cells with the node group.
    """
    group = [p for p in term.parents if p in nodes]
    return [
        (p, f"{tag}{group}" if joint and len(group) > 1 else tag)
        for p, tag, joint in term.cells()
        if p in nodes
    ]


# %% public classes --------------------------------------------------------------------
class ReadoutsMixin:
    """The stateless read-outs, mixed into [`CausalFlowDAG`][tramdag.CausalFlowDAG]."""

    @torch.no_grad()
    def shift_curve(self, node: str, parent: str, grid) -> np.ndarray:
        """Evaluate one fitted shift term on a 1-D grid of parent values.

        The parent runs over ``grid`` with the term's other inputs absent, so the
        term must read exactly this one parent and no source (an
        ``LS``, or a ``CS`` of one parent and no source).
        The evaluation runs through the term's own ``forward``, so custom
        terms work too. The grid is copied: torch warns on
        a non-writable numpy array, which a broadcast or read-only grid is.

        Parameters
        ----------
        node : str
            Name of the node that carries the term.
        parent : str
            The term's key in the node's shifts: the parent's name.
        grid : array-like
            Parent values at which to evaluate the term, shape ``(m,)``.

        Returns
        -------
        np.ndarray
            The shift values, shape ``(m,)``: the curve a replication plots
            against the data-generating truth.

        Raises
        ------
        KeyError
            If ``node`` is unknown, or the node has no shift term keyed
            ``parent``.
        ValueError
            If the term keyed ``parent`` reads other inputs than ``parent``
            alone, such as a joint ``CS``, a ``CS`` with sources or a
            ``VC`` with modifiers.
        TypeError
            If ``parent`` is an ordinal node.
        """
        nd = self._find_node(node)
        if parent not in nd.shifts:
            raise KeyError(
                f"node {node!r} has no shift term keyed {parent!r}; "
                f"available: {sorted(nd.shifts)}"
            )
        term = nd.shifts[parent]
        if term.parents != (parent,) or parent in nd.sources:
            raise ValueError(
                f"shift_curve: term {parent!r} reads {term.parents!r}; pass the "
                "key of a term that reads exactly one node parent and no source"
            )
        if isinstance(self.spec[parent], OrdinalNode):
            raise TypeError(
                f"{parent!r} is an ordinal parent, so it enters the term "
                "one-hot over all its levels and a 1-D grid of level indices "
                "is not its input. Read its effect with ls_coefficients() "
                "instead, whose weights are the level contrasts."
            )
        x = torch.as_tensor(np.array(grid), dtype=self._dtype, device=self.device)
        return term(nd.inputs({parent: x}), len(x)).cpu().numpy().ravel()

    def _find_vc_module(self, node: str, t: str | None) -> VaryingCoefficientModule:
        """Find the VC module of ``node`` on the treatment ``t``.

        ``t`` may be ``None`` when the node has one VC term.
        """
        nd = self._find_node(node)
        vcs = {
            m.key: m
            for m in nd.shifts.values()
            if isinstance(m, VaryingCoefficientModule)
        }
        if not vcs:
            raise ValueError(f"node {node!r} has no VC term")
        if t is None:
            if len(vcs) > 1:
                raise ValueError(
                    f"node {node!r} has several VC terms ({sorted(vcs)}); "
                    "pass t=<treatment name>"
                )
            t = next(iter(vcs))
        if t not in vcs:
            raise KeyError(f"node {node!r} has no VC term on {t!r} (has {sorted(vcs)})")
        return vcs[t]

    @torch.no_grad()
    def varying_coefficients(
        self,
        df: pd.DataFrame,
        node: str,
        *,
        t: str | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        r"""Evaluate the fitted effect function $\beta(x)$ of a ``VC`` term.

        The value is $\beta_0 + b_\Theta(\text{modifiers})$, in closed form from the
        fitted term; only the modifier columns of ``df`` are read. It lives on
        the node's latent scale.

        Parameters
        ----------
        df : pd.DataFrame
            Rows at which to evaluate $\beta$. Must contain every modifier
            column of the term.
        node : str
            Name of the node that carries the VC term.
        t : str | None, optional
            Treatment name of the VC term. Optional when the node has
            exactly one VC term.
        batch_size : int | None, optional
            Rows per chunk; ``None``, the default, runs all rows at once. The
            rows of the result do not depend on it.

        Returns
        -------
        np.ndarray
            The $\beta$ values, shape ``(n,)``. Constant when the term has
            no modifiers.

        Raises
        ------
        KeyError
            If ``node`` is unknown, if the node has no VC term on ``t``, or
            if a modifier column is missing from ``df``.
        ValueError
            If the node has no VC term, or if ``t`` is omitted while the
            node has several VC terms.
        """
        vc = self._find_vc_module(node, t)
        values = self._tensorize(df, vc.mods)
        nodes = [self._find_node(node)]
        return (
            self._map_rows(
                lambda _, x, m: vc.beta(x, m), values, nodes, batch_size, len(df)
            )
            .cpu()
            .numpy()
        )

    def ls_coefficients(self) -> dict[str, dict[str, np.ndarray]]:
        """Give the per-node linear-shift weights.

        A continuous parent has one weight. An ordinal parent has one weight
        per level (its one-hot encoding), identified only up to a common
        constant, so read them as differences ``w[k] - w[0]``. Only ``LS``
        terms have a weight; ``CS`` and ``VC`` shifts are skipped.

        Returns
        -------
        dict[str, dict[str, np.ndarray]]
            The weights, as ``{node: {parent: array}}``. A node without
            linear-shift terms is absent.
        """
        weights = {name: self.nodes[name].ls_coefficients() for name in self.order}
        return {name: w for name, w in weights.items() if w}

    def to_matrix(self) -> pd.DataFrame:
        """Give the labeled adjacency matrix of term effects.

        Returns
        -------
        pd.DataFrame
            Rows are parents and columns are children. A cell holds the
            term tag: ``"LS"``, ``"CS"``, ``"CI"``, ``"VC"`` for a VC
            treatment, or ``"VCm"`` for a VC modifier. An empty cell means
            there is no edge. A multi-parent term carries its parent group
            as a suffix. When several terms share a cell, their tags join
            with ``"+"``. The matrix holds the modelled nodes only, so a
            source has no row, its edges no cell, and no place in a suffix.
        """
        m = pd.DataFrame("", index=list(self.order), columns=list(self.order))
        for child in self.order:
            for term in self.spec[child].terms:
                for p, tag in _list_node_cells(term, self.order):
                    cur = m.loc[p, child]
                    m.loc[p, child] = f"{cur}+{tag}" if cur else tag
        return m

    @torch.no_grad()
    def intercept_contributions(
        self, df: pd.DataFrame, node: str, *, batch_size: int | None = None
    ) -> dict:
        r"""Decompose a complex intercept into mean-centered per-parent parts.

        Each network's output over the rows of ``df`` is centered to mean zero
        per parameter; the removed means collect into ``baseline``, so
        $\vartheta(\mathrm{pa}) = \text{baseline} + \sum \text{contributions}$ exactly.
        Post-hoc only: it reads the fitted weights and changes nothing.

        Parameters
        ----------
        df : pd.DataFrame
            Rows over which to center and at which to evaluate the
            contributions. Must contain every parent and source of
            the intercept.
        node : str
            Name of a node whose intercept term has parents or sources.
        batch_size : int | None, optional
            As in [`varying_coefficients`][].

        Returns
        -------
        dict
            Two keys. ``"baseline"`` is the absorbed constant, a ``(P,)``
            array: the sum of the per-term means. ``P`` is the node's
            transform-parameter count, the ``n_params`` of its likelihood.
            ``"contributions"`` is ``{term_label: (n, P) array}``: each
            term's mean-centered contribution at each row, columns summing
            to about zero over the rows. ``term_label`` is the network's
            parents, then its sources, joined by ``"+"``.

        Raises
        ------
        KeyError
            If ``node`` is unknown, or if a parent or source of the
            intercept is missing from ``df``.
        ValueError
            If the node's intercept term has no parents and no sources.

        Notes
        -----
        The intercept module gives one part per network, through its
        ``split_theta``: one per parent for an additive intercept, one for a
        joint intercept. The contributions live in the transform's
        unconstrained parameter space, before the monotonicity constraint.
        """
        nd = self._find_node(node)
        groups = nd.intercept.groups
        if not groups:
            raise ValueError(
                f"node {node!r} has no complex-intercept (I) terms with parents "
                "or sources. "
                "Its intercept is unconditional, so there is nothing to decompose."
            )

        def compute_chunk(chunk: dict, x: dict, m: int) -> tuple:
            return tuple(nd.intercept.split_theta(x, m))

        values = self._tensorize(df, nd.intercept.ci_parents)
        raws = self._map_rows(compute_chunk, values, [nd], batch_size)
        means = [raw.mean(dim=0) for raw in raws]
        return {
            "baseline": sum(means).cpu().numpy(),
            "contributions": {
                "+".join(g): (r - m).cpu().numpy()
                for g, r, m in zip(groups, raws, means, strict=True)
            },
        }

    @torch.no_grad()
    def design_matrix(
        self, df: pd.DataFrame, node: str, *, drop_first: bool = False
    ) -> pd.DataFrame:
        """Encode a node's parents the way an ``LS`` reads them.

        A continuous parent stays raw in one column named after it. An
        ordinal parent becomes one column per level, named
        ``"{parent}[{k}]"``, the same one-hot the flow builds internally.

        Use ``drop_first=True`` to get the design a classical reference
        expects (``statsmodels`` ``OrderedModel``, R ``polr``). It drops the
        first column of each parent whose encoding has several columns, the
        level 0 of a one-hot ordinal parent, so the remaining coefficients
        match ``w[k] - w[0]`` on the flow side. The columns follow the
        ``LS`` score columns: one per encoding column.

        Parameters
        ----------
        df : pd.DataFrame
            Rows to encode. Must contain every parent column of ``node``.
        node : str
            Name of the node whose parents are encoded.
        drop_first : bool, optional
            Drop the first column of each multi-column parent, by default
            ``False``.

        Returns
        -------
        pd.DataFrame
            One column per encoded feature, indexed like ``df``.

        Raises
        ------
        KeyError
            If ``node`` is unknown, or ``df`` lacks a parent column.
        ValueError
            If an ordinal parent value is not a level index.
        """
        nd = self._find_node(node)
        x = nd.inputs(self._tensorize(df, nd.parents))
        cols: dict[str, np.ndarray] = {}
        for p in nd.parents:
            arr = x[p].cpu().numpy()
            if arr.shape[1] == 1:
                cols[p] = arr[:, 0]
            else:
                for k in range(1 if drop_first else 0, arr.shape[1]):
                    cols[f"{p}[{k}]"] = arr[:, k]
        return pd.DataFrame(cols, index=df.index)

    @torch.no_grad()
    def scores(
        self, df: pd.DataFrame, node: str, *, batch_size: int | None = None
    ) -> pd.DataFrame:
        r"""Give the scores $\psi_i = \partial \ell_i / \partial \beta$ per observation.

        The scores cover every ``LS`` weight and the ``beta0`` of every ``VC``
        term. ``CS`` terms carry no interpretable coefficient, so this method
        skips them.

        Parameters
        ----------
        df : pd.DataFrame
            Observations. Must contain the node, its parents, its sources, and
            the propensity inputs of centered VC terms.
        node : str
            Name of the node whose coefficients are scored.
        batch_size : int | None, optional
            As in [`varying_coefficients`][].

        Returns
        -------
        pd.DataFrame
            One column per coefficient, shape ``(n, k)``, indexed like ``df``.
            A continuous ``LS`` parent gives one column, named after the
            parent. An ordinal ``LS`` parent gives one column per one-hot
            level, named ``"{parent}[{k}]"``; a row's score sits in the column
            of its level and the other columns are 0. A ``VC`` term gives one
            column named after its treatment, which holds the ``beta0`` score.
            For a binary ordinal treatment that score belongs to the identified
            contrast of level 1 against level 0. ``CS`` and ``CI`` terms give no
            column.

        Notes
        -----
        The scores are not free of ``y``, because the derivative of the log-likelihood
        needs the node column ``x``. The scores also need the ``e_hat`` inputs of
        centered terms.

        Raises
        ------
        KeyError
            If ``node`` is unknown, or if a needed column is missing from
            ``df``.
        ValueError
            If the node has no ``LS`` or ``VC`` term.
        """
        nd = self._find_node(node)

        def compute_chunk(chunk: dict, x: dict, n: int) -> dict[str, torch.Tensor]:
            x = self._inputs(nd, x, n)
            theta, shift = nd(x, n)
            dlds = nd.likelihood.dl_ds(theta, shift, chunk[node])
            out = {}
            for m in nd.shifts.values():
                out |= m.score_columns(x, n, dlds)
            return {k: torch.as_tensor(v) for k, v in out.items()}

        values = self._tensorize(df, [node, *self._list_query_columns([nd])])
        joined = self._map_rows(compute_chunk, values, [nd], batch_size)
        cols = {k: v.numpy() for k, v in joined.items()}
        if not cols:
            raise ValueError(
                f"node {node!r} has no LS or VC terms. Shift scores need "
                "at least one interpretable shift coefficient."
            )
        return pd.DataFrame(cols, index=df.index)

    @torch.no_grad()
    def effect_modifier_scan(
        self,
        df: pd.DataFrame,
        node: str,
        *,
        t: str,
        candidates: list[str] | None = None,
        column: str | None = None,
        batch_size: int | None = None,
    ) -> pd.DataFrame:
        r"""Scan the ``t``-coefficient scores for effect-modifier drift.

        This is the M-fluctuation test of Zeileis & Hornik (2007) on the raw
        treatment score, without the decorrelation from the other coefficients.
        For each candidate covariate the scan orders the treatment coefficient's
        scores by it, forms the scaled cumulative sum
        $B_j = \sum_{i \le j} \psi_{(i)} / (\mathrm{sd}(\psi)\sqrt{n})$ and reports
        $\sup_j |B_j|$ with its Kolmogorov p-value and the 5% critical value.

        Parameters
        ----------
        df : pd.DataFrame
            Observations, as for [`scores`][tramdag.flow.CausalFlowDAG.scores].
        node : str
            Name of the outcome node.
        t : str
            Name of the treatment. Its scores column is ``t`` itself for a
            continuous ``LS`` parent or a VC term (the ``beta0`` score), and the
            identified level-1 column
            ``"{t}[1]"`` for a binary ordinal LS parent.
        candidates : list[str] | None, optional
            Candidate covariates. Defaults to every node that is not ``t``,
            not ``node`` and not a descendant of ``t``: a modifier is fixed
            before the treatment, and a descendant would pick up the effect
            itself.
        column : str | None, optional
            Score column to scan, overriding the ``t``-derived choice. This is the
            way to scan one level contrast of a multi-level ordinal
            treatment (e.g. ``"t[2]"``), which has no single default column.
        batch_size : int | None, optional
            As in [`scores`][tramdag.flow.CausalFlowDAG.scores].

        Returns
        -------
        pd.DataFrame
            Indexed by candidate, sorted by ``stat`` descending, with columns
            ``stat``, ``p_value``, ``crit_5pct`` and ``flag``
            (``stat > crit_5pct``).

        Raises
        ------
        KeyError
            If no score column exists for ``t`` on ``node``.
        ValueError
            If the score column is constant.
        """
        psi_df = self.scores(df, node, batch_size=batch_size)
        if column is not None:
            if column not in psi_df.columns:
                raise KeyError(
                    f"no score column {column!r} on node {node!r} "
                    f"(have {list(psi_df.columns)})"
                )
            col = column
        elif t in psi_df.columns:
            col = t
        elif f"{t}[1]" in psi_df.columns and f"{t}[2]" not in psi_df.columns:
            col = f"{t}[1]"
        else:
            raise KeyError(
                f"no score column for treatment {t!r} on node {node!r} "
                f"(have {list(psi_df.columns)}). For a multi-level ordinal "
                "treatment pass column= with the level contrast to scan."
            )
        psi = psi_df[col].to_numpy()
        n = len(psi)
        sd = psi.std()
        if sd == 0:
            raise ValueError(
                f"score column {col!r} is constant; there is nothing to scan"
            )

        if candidates is None:
            candidates = list_default_candidates(self, node, t)
        scale = sd * math.sqrt(n)
        orders = {c: np.argsort(df[c].to_numpy(), kind="stable") for c in candidates}
        stat = pd.Series(
            {
                c: float(np.abs(np.cumsum(psi[o]) / scale).max())
                for c, o in orders.items()
            },
            dtype=float,
        )
        out = pd.DataFrame(
            {
                "stat": stat,
                "p_value": stat.map(sup_bb_pvalue),
                "crit_5pct": CRIT_5PCT,
                "flag": stat > CRIT_5PCT,
            }
        )
        return out.sort_values("stat", ascending=False)
