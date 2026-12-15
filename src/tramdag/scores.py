r"""The helpers of the scores and of the effect-modifier scan.

The scores $\psi_i = \partial \ell_i / \partial \beta$ are analytic: every shift
coefficient enters the latent additively, so
$\partial \ell_i / \partial \beta = (\partial \ell_i / \partial s_i)\, x_i$ with the
latent-scale derivative in closed form (``compute_dl_ds``). The scan orders
one coefficient's scores by a candidate covariate and reports a CUSUM
statistic with its p-value (``sup_bb_pvalue``). The read-out methods
[`scores`][tramdag.flow.CausalFlowDAG.scores] and
[`effect_modifier_scan`][tramdag.flow.CausalFlowDAG.effect_modifier_scan] use
them; ``docs/scores.md`` is the guide.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import math

import torch

from .transforms import ordinal_bounds

# %% global variables ------------------------------------------------------------------
__all__ = ["sup_bb_pvalue"]

CRIT_5PCT = 1.3581


# %% public functions ------------------------------------------------------------------
def compute_dl_ds(nd, feats: dict, x: torch.Tensor) -> torch.Tensor:
    r"""Give $\partial \ell_i / \partial s_i$, shape ``(n,)``.

    This is the closed-form derivative of the per-row log-likelihood with
    respect to the total shift $s$ of the node.

    The forms are in the scores guide (`docs/scores.md`).
    """
    theta, shift = nd.theta_shift(feats, x.shape[0])
    if nd.kind == "continuous":
        z0, _ = nd.ut.forward(theta, x)
        return 1.0 - 2.0 * torch.sigmoid(z0 + shift)
    lower, upper = ordinal_bounds(theta, shift, x)
    sl, su = torch.sigmoid(lower), torch.sigmoid(upper)
    return (sl * (1 - sl) - su * (1 - su)) / (su - sl)


def list_default_candidates(flow, node: str, t: str) -> list[str]:
    """Give every node that is neither ``t``, ``node`` nor a descendant of ``t``.

    Parents come first in ``flow.order``, so one pass finds all descendants.
    """
    after_t = {t}
    for name in flow.order:
        if after_t & set(flow.nodes[name].parents):
            after_t.add(name)
    return [c for c in flow.order if c not in after_t | {node}]


def sup_bb_pvalue(stat: float) -> float:
    """Give ``P(sup |Brownian bridge| > stat)``, the Kolmogorov series.

    Parameters
    ----------
    stat : float
        Observed supremum statistic.

    Returns
    -------
    float
        The p-value, clipped to [0, 1].

    Notes
    -----
    The series has 100 terms, and all are needed. The k-th term is
    ``exp(-2 k^2 stat^2)``. It underflows past ``k`` about 10 only for a large
    statistic. A small statistic converges slowly. At ``stat = 0.02``, a cut at
    ``k = 10`` returns 0.084 where the full series gives 0.9997. A perfectly
    stable coefficient then looks significant. ``stat = 0.2`` still needs 20
    terms.

    The function returns 1.0 for ``stat <= 0``. There the series alternates to
    0.0, which is the wrong tail.
    """
    if stat <= 0:
        return 1.0
    s = sum(
        (-1) ** (k + 1) * math.exp(-2.0 * k * k * stat * stat) for k in range(1, 101)
    )
    return min(1.0, max(0.0, 2.0 * s))
