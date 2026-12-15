r"""The score derivative, the scan candidates and the scan p-value.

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
def compute_dl_ds(nd, values: dict, reps: dict, x: torch.Tensor) -> torch.Tensor:
    r"""Give $\partial \ell_i / \partial s_i$, shape ``(n,)``.

    This is the closed-form derivative of the per-row log-likelihood with
    respect to the total shift $s$ of the node. ``values`` and ``reps`` are
    the arguments of [`Node.theta_shift`][tramdag.nodes.Node.theta_shift].

    The forms are in the scores guide (`docs/scores.md`).
    """
    theta, shift = nd.theta_shift(values, reps, x.shape[0])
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
    descendants = {t}
    for name in flow.order:
        if descendants & set(flow.nodes[name].parents):
            descendants.add(name)
    return [c for c in flow.order if c not in descendants | {node}]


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
    The series has 100 terms; the scores guide (docs/scores.md) says why.
    The function returns 1.0 for ``stat <= 0``, where the series alternates
    to 0.0.
    """
    if stat <= 0:
        return 1.0
    s = sum(
        (-1) ** (k + 1) * math.exp(-2.0 * k * k * stat * stat) for k in range(1, 101)
    )
    return min(1.0, max(0.0, 2.0 * s))
