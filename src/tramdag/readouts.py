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
from .scores import CRIT_5PCT, compute_dl_ds, list_default_candidates, sup_bb_pvalue

# %% global variables ------------------------------------------------------------------
__all__ = ["ReadoutsMixin"]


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
        terms work too. The grid is copied, as in ``_tensorize``: torch warns on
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
            ``VC`` with modifiers, or if ``parent`` is an ordinal node.
        """
        nd = self._find_node(node)
        if parent not in nd.shifts:
            raise KeyError(
                f"node {node!r} has no shift term keyed {parent!r}; "
                f"available: {sorted(nd.shifts)}"
            )
        term = nd.shifts[parent]
        inputs = (*term.parents, *term.context)
        if term.parents != (parent,):
            raise ValueError(
                f"shift_curve: term {parent!r} reads {inputs!r}; pass the key "
                "of a term that reads exactly one node parent and no source"
            )
        if self.spec[parent].kind == "ordinal":
            raise ValueError(
                f"{parent!r} is an ordinal parent, so it enters the term "
                "one-hot over all its levels and a 1-D grid of level indices "
                "is not its input. Read its effect with ls_coefficients() "
                "instead, whose weights are the level contrasts."
            )
        x = torch.as_tensor(np.array(grid), dtype=self._dtype, device=self.device)
        x = x.view(-1, 1)
        curve = term({parent: x})
        return curve.cpu().numpy().ravel()

    def _find_vc_term(self, node: str, t: str | None) -> tuple:
        """Find the node, treatment name and modifiers of one VC term."""
        nd = self._find_node(node)
        vcs = {
            m.key: m.mods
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
        return nd, t, vcs[t]

    @torch.no_grad()
    def varying_coefficients(
        self, df: pd.DataFrame, node: str, *, t: str | None = None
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
        nd, t, mods = self._find_vc_term(node, t)
        vc = nd.shifts[t]
        feats = self._encode_features(self._tensorize(df, mods)) if mods else {}
        return vc.beta(vc.gather_modifiers(feats), len(df)).cpu().numpy()

    @torch.no_grad()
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
            source has no row and its edges no cell.
        """
        m = pd.DataFrame("", index=list(self.order), columns=list(self.order))
        for child in self.order:
            for term in self.nodes[child].node_spec.terms:
                for p, tag, joint in term.cells():
                    if joint:
                        tag = f"{tag}{list(term.parents)}"
                    cur = m.loc[p, child]
                    m.loc[p, child] = f"{cur}+{tag}" if cur else tag
        return m

    @torch.no_grad()
    def intercept_contributions(self, df: pd.DataFrame, node: str) -> dict:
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
            Name of a node whose intercept term has parents or sources
            columns.

        Returns
        -------
        dict
            Three keys. ``"baseline"`` is the absorbed constant, a ``(P,)``
            array: the sum of the per-term means. ``P`` is the node's
            transform-parameter count: ``ut.n_params`` for a continuous
            node, ``levels - 1`` cutpoint parameters for an ordinal node.
            ``"contributions"`` is ``{term_label: (n, P) array}``: each
            term's mean-centered contribution at each row, columns summing
            to about zero over the rows. ``term_label`` is the network's
            parents, then its sources, joined by ``"+"``.
            ``"parents"`` is ``{term_label: tuple(input_names)}``.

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
        context = nd.intercept.context
        values = self._tensorize(df, [*nd.intercept.ci_parents, *context])
        feats = self._encode_features(values) | {c: values[c] for c in context}
        raws = nd.intercept.split_theta(feats, len(df))
        groups = [(*grp, *context) for grp in groups]

        contributions: dict[str, np.ndarray] = {}
        parents: dict[str, tuple] = {}
        baseline = None
        for raw, grp in zip(raws, groups, strict=True):
            mean = raw.mean(dim=0, keepdim=True)
            label = "+".join(grp)
            contributions[label] = (raw - mean).cpu().numpy()
            parents[label] = grp
            baseline = mean if baseline is None else baseline + mean
        return {
            "baseline": baseline.cpu().numpy().ravel(),
            "contributions": contributions,
            "parents": parents,
        }

    @torch.no_grad()
    def design_matrix(
        self, df: pd.DataFrame, node: str, *, drop_first: bool = False
    ) -> pd.DataFrame:
        """Encode a node's parents the way the flow feeds them to its shifts.

        A continuous parent stays raw in one column named after it. An
        ordinal parent becomes one column per level, named
        ``"{parent}[{k}]"``, the same one-hot the flow builds internally.

        Use ``drop_first=True`` to get the design a classical reference
        expects (``statsmodels`` ``OrderedModel``, R ``polr``). It drops the
        level-0 column of each ordinal parent, so the remaining coefficients
        match ``w[k] - w[0]`` on the flow side.

        Parameters
        ----------
        df : pd.DataFrame
            Rows to encode. Must contain every parent column of ``node``.
        node : str
            Name of the node whose parents are encoded.
        drop_first : bool, optional
            Drop each ordinal parent's level-0 column, by default ``False``.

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
        feats = nd.features(self._tensorize(df, nd.parents))
        cols: dict[str, np.ndarray] = {}
        for p in nd.parents:
            arr = feats[p].cpu().numpy()
            if self.spec[p].kind == "continuous":
                cols[p] = arr[:, 0]
            else:
                for k in range(1 if drop_first else 0, arr.shape[1]):
                    cols[f"{p}[{k}]"] = arr[:, k]
        return pd.DataFrame(cols, index=df.index)

    @torch.no_grad()
    def scores(self, df: pd.DataFrame, node: str) -> pd.DataFrame:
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
        needed = [*nd.parents, node, *self._list_query_side_columns(nd)]
        values = self._tensorize(df, needed)
        feats = nd.features(values)
        feats |= self._gather_side_columns(nd, values, len(df))
        dlds = compute_dl_ds(nd, feats, values[node])

        cols: dict[str, np.ndarray] = {}
        for m in nd.shifts.values():
            cols.update(m.score_columns(feats, dlds))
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
        psi_df = self.scores(df, node)
        if column is not None:
            if column not in psi_df.columns:
                raise KeyError(
                    f"no score column {column!r} on node {node!r} "
                    f"(have {list(psi_df.columns)})"
                )
            col = column
        elif t in psi_df.columns:
            col = t
        elif (
            t in self.spec
            and self.spec[t].kind == "ordinal"
            and self.spec[t].levels == 2
            and f"{t}[1]" in psi_df.columns
        ):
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
        rows = {}
        for c in candidates:
            order = np.argsort(df[c].to_numpy(), kind="stable")
            b = np.cumsum(psi[order]) / (sd * math.sqrt(n))
            stat = float(np.abs(b).max())
            rows[c] = {
                "stat": stat,
                "p_value": sup_bb_pvalue(stat),
                "crit_5pct": CRIT_5PCT,
                "flag": stat > CRIT_5PCT,
            }
        out = pd.DataFrame.from_dict(
            rows, orient="index", columns=["stat", "p_value", "crit_5pct", "flag"]
        )
        return out.sort_values("stat", ascending=False)
