"""Univariate transforms, the ordinal likelihood and the logistic latent.

``docs/model.md`` is the guide to the model that they form.

Notes
-----
``BOUND`` is the half-width $B$ of the pre-scaled domain $[-B, B]$.
``RANGE_Q`` is the quantile level of the range pre-map. The flow calibration
and ``Bernstein.marginal_init_theta`` must use the same level.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import logsigmoid, softplus
from zuko.transforms import (
    BernsteinTransform,
    MonotonicAffineTransform,
    MonotonicRQSTransform,
)

# %% global variables ------------------------------------------------------------------
__all__ = [
    "Affine",
    "Bernstein",
    "InputTransform",
    "MinMax",
    "OrdinalCutpoints",
    "Spline",
    "Standardize",
    "logistic_icdf",
    "logistic_log_prob",
    "ordinal_abduct",
    "ordinal_bounds",
    "ordinal_cutpoints",
    "ordinal_log_prob",
    "ordinal_marginal_init_theta",
    "ordinal_pmf",
    "ordinal_sample",
    "sample_logistic",
]

BOUND = 5.0

RANGE_Q = 0.05

_CDF_EPS = 1e-3

_U_EPS = 1e-7


# %% private functions -----------------------------------------------------------------
def _log1mexp(x: Tensor) -> Tensor:
    r"""Give $\log(1 - e^{x})$ for $x \le 0$, stable on both sides of $\log 2$.

    Notes
    -----
    Each branch gets its own clamped input. The unused branch then cannot
    produce inf or NaN gradients.
    """
    branch = x > -math.log(2.0)
    x_hi = x.clamp(min=-math.log(2.0))
    x_lo = x.clamp(max=-math.log(2.0))
    return torch.where(
        branch, torch.log(-torch.expm1(x_hi)), torch.log1p(-torch.exp(x_lo))
    )


# %% public functions ------------------------------------------------------------------
def ordinal_bounds(
    theta_tilde: Tensor, shift: Tensor, y: Tensor
) -> tuple[Tensor, Tensor]:
    """Give the shifted cutpoint interval of each observed level.

    Parameters
    ----------
    theta_tilde : Tensor
        Unconstrained cutpoint parameters, shape ``(n, levels - 1)``.
    shift : Tensor
        The node's shift, shape ``(n,)``.
    y : Tensor
        Observed levels ``0..levels-1``, shape ``(n,)``.

    Returns
    -------
    tuple[Tensor, Tensor]
        The lower and upper shifted cutpoint of each row's level, ``(n,)`` each.
    """
    cut = ordinal_cutpoints(theta_tilde) - shift.view(-1, 1)
    idx = torch.arange(theta_tilde.shape[0], device=theta_tilde.device)
    y = y.long()
    return cut[idx, y], cut[idx, y + 1]


def ordinal_cutpoints(theta_tilde: Tensor) -> Tensor:
    r"""Constrain unconstrained parameters to increasing cutpoints.

    The cutpoints are $\tilde\vartheta_0$ followed by
    $\tilde\vartheta_0 + \mathrm{cumsum}(\exp \tilde\vartheta_{1:})$, with
    $\pm\infty$ at both ends.

    Parameters
    ----------
    theta_tilde : Tensor
        Unconstrained cutpoint parameters, shape ``(n, K-1)``.

    Returns
    -------
    Tensor
        Increasing cutpoints with ``-inf``/``+inf`` ends, shape
        ``(n, K+1)``.

    Notes
    -----
    For ``K == 2``, ``theta_tilde[:, 1:]`` is empty and its ``cumsum`` has shape
    ``(n, 0)``. This case needs no special treatment.
    """
    n = theta_tilde.shape[0]
    first = theta_tilde[:, :1]
    rest = first + torch.cumsum(torch.exp(theta_tilde[:, 1:]), dim=1)
    return torch.cat(
        [
            theta_tilde.new_full((n, 1), -torch.inf),
            first,
            rest,
            theta_tilde.new_full((n, 1), torch.inf),
        ],
        dim=1,
    )


def ordinal_marginal_init_theta(counts) -> Tensor:
    r"""Give the unconstrained cutpoint parameters that match class counts.

    The marginal $P(Y \le k) = \sigma(\vartheta_k)$ of the result matches
    the empirical class frequencies.

    Parameters
    ----------
    counts : array-like
        Per-class count vector, length K. An empty class is handled by
        ``_CDF_EPS``.

    Returns
    -------
    Tensor
        The unconstrained parameters ``theta_tilde``, shape ``(K-1,)``.

    Notes
    -----
    Inverts ``ordinal_cutpoints``: the targets are
    $c_k = \operatorname{logit} \hat F(k)$ from the empirical CDF, clamped off 0
    and 1.
    """
    counts = np.asarray(counts, dtype=np.float64)
    p = counts / counts.sum()
    F = np.clip(np.cumsum(p)[:-1], _CDF_EPS, 1 - _CDF_EPS)
    c = np.log(F) - np.log1p(-F)
    diffs = np.maximum(np.diff(c), _CDF_EPS)
    return torch.as_tensor(np.concatenate([c[:1], np.log(diffs)]))


def ordinal_log_prob(theta_tilde: Tensor, shift: Tensor, y: Tensor) -> Tensor:
    r"""Give $\log P(Y = y \mid \vartheta, s)$.

    The model is $P(Y \le k) = \sigma(\vartheta_k - s)$.

    Parameters
    ----------
    theta_tilde : Tensor
        Unconstrained cutpoint parameters, shape ``(n, K-1)``.
    shift : Tensor
        Total shift, shape ``(n,)``.
    y : Tensor
        Observed levels in ``0..K-1``, shape ``(n,)``.

    Returns
    -------
    Tensor
        The log probabilities, shape ``(n,)``.

    Notes
    -----
    Computed in log-space as ``logsigmoid(b) + log1mexp(logsigmoid(a) -
    logsigmoid(b))``, taking per element the better-conditioned side (the CDF
    or the survival side). Do not replace this with the difference of two
    sigmoids: that form has exactly zero gradient once the sigmoids saturate
    in float32, and a node stuck there never recovers.

    The survival side is the CDF side of the negated, swapped bounds. One
    evaluation with flipped inputs replaces the computation of both sides and the
    selection between them.
    """
    lower, upper = ordinal_bounds(theta_tilde, shift, y)
    flip = upper + lower > 0
    a = torch.where(flip, -upper, lower)
    b = torch.where(flip, -lower, upper)
    return logsigmoid(b) + _log1mexp((logsigmoid(a) - logsigmoid(b)).clamp(max=-1e-7))


def ordinal_pmf(theta_tilde: Tensor, shift: Tensor) -> Tensor:
    """Give the class probabilities of every row.

    Parameters
    ----------
    theta_tilde : Tensor
        Unconstrained cutpoint parameters, shape ``(n, K-1)``.
    shift : Tensor
        Total shift, shape ``(n,)``.

    Returns
    -------
    Tensor
        The class probabilities, shape ``(n, K)``.
    """
    cdf = torch.sigmoid(ordinal_cutpoints(theta_tilde) - shift.view(-1, 1))
    return cdf[:, 1:] - cdf[:, :-1]


def ordinal_sample(theta_tilde: Tensor, shift: Tensor, z: Tensor) -> Tensor:
    r"""Map latents to ordinal levels.

    The rule is $x = \#\{j : \vartheta_j - s < z\}$ over the finite cutpoints.

    Parameters
    ----------
    theta_tilde : Tensor
        Unconstrained cutpoint parameters, shape ``(n, K-1)``.
    shift : Tensor
        Total shift, shape ``(n,)``.
    z : Tensor
        Latent values, shape ``(n,)``.

    Returns
    -------
    Tensor
        The levels as floats, shape ``(n,)``.
    """
    finite = ordinal_cutpoints(theta_tilde)[:, 1:-1] - shift.view(-1, 1)
    return (z.view(-1, 1) > finite).sum(dim=1).to(shift.dtype)


def ordinal_abduct(
    theta_tilde: Tensor,
    shift: Tensor,
    y: Tensor,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Abduct the latent of an ordinal node (the abduction step).

    The latent is drawn from the standard logistic, truncated to the
    interval that is consistent with the observed level.

    Parameters
    ----------
    theta_tilde : Tensor
        Unconstrained cutpoint parameters, shape ``(n, K-1)``.
    shift : Tensor
        Total shift, shape ``(n,)``.
    y : Tensor
        Observed levels in ``0..K-1``, shape ``(n,)``.
    generator : torch.Generator | None, optional
        Random source for the truncated draw, by default ``None``.

    Returns
    -------
    Tensor
        The latents, shape ``(n,)``.
    """
    lower, upper = ordinal_bounds(theta_tilde, shift, y)
    u_lo, u_hi = torch.sigmoid(lower), torch.sigmoid(upper)
    u = u_lo + (u_hi - u_lo) * torch.rand(
        lower.shape, device=lower.device, generator=generator
    )
    return logistic_icdf(u)


def logistic_log_prob(z: Tensor) -> Tensor:
    """Give the log density of the standard logistic at ``z``, same shape."""
    return -z - 2.0 * softplus(-z)


def logistic_icdf(u: Tensor) -> Tensor:
    r"""Give the standard logistic quantile at probability ``u``, same shape.

    ``u`` is clamped off 0 and 1 by ``_U_EPS``, which caps $|z|$ at about 16.1.
    """
    return torch.logit(u, eps=_U_EPS)


def sample_logistic(shape, device=None, generator=None) -> Tensor:
    """Draw standard logistic samples of the given ``shape``.

    Parameters
    ----------
    shape : tuple[int, ...]
        Shape of the sample tensor.
    device : torch.device | str | None, optional
        Target device, by default ``None``.
    generator : torch.Generator | None, optional
        Random source for a reproducible draw, by default ``None``.

    Returns
    -------
    Tensor
        The samples.
    """
    return logistic_icdf(torch.rand(shape, device=device, generator=generator))


# %% private classes -------------------------------------------------------------------
class _ScaledUT(torch.nn.Module):
    r"""Base class for the scaled univariate transforms.

    An affine pre-map takes $[x_{\min}, x_{\max}]$ to $[-B, B]$ with
    $B$ = ``BOUND``, then a zuko transform maps to the latent scale.
    Subclasses define ``n_params`` and ``_build(theta) -> zuko Transform``.
    The Jacobian term takes its dtype from the range buffers. A float64 flow then
    stays float64, without float32 literal promotion, inside ``fit_classical``.

    Parameters
    ----------
    range_q : float, optional
        Quantile level of the domain pre-map: the flow's calibration maps the train
        ``range_q``/``1 - range_q`` quantiles onto ``[-B, B]``, by default
        ``RANGE_Q`` (5%/95%); ``0.0`` maps the data min/max.
    """

    def __init__(self, range_q: float = RANGE_Q):
        super().__init__()
        if not 0.0 <= range_q < 0.5:
            raise ValueError(f"range_q must be in [0, 0.5), got {range_q!r}")
        self.range_q = range_q
        self.register_buffer("xmin", torch.tensor(0.0))
        self.register_buffer("xmax", torch.tensor(1.0))

    def marginal_init_theta(self, column: np.ndarray | None) -> Tensor | None:
        """Give the calibrated marginal start, or ``None`` for no such start.

        ``Bernstein`` overrides with its empirical-marginal start; a
        spline or affine transform has none.

        Parameters
        ----------
        column : numpy.ndarray | None
            The node's raw training column. ``None`` asks for the
            data-free start.
        """
        return None

    def calibrate(self, column) -> None:
        """Map the ``range_q``/``1 - range_q`` quantiles of ``column`` to the domain.

        ``column`` is the node's training column, a ``pandas.Series`` named
        after the node.

        Raises
        ------
        ValueError
            If the two quantiles coincide.
        """
        q = column.quantile([self.range_q, 1.0 - self.range_q])
        if q.iloc[1] <= q.iloc[0]:
            raise ValueError(
                f"node {column.name!r}: the {self.range_q:.0%} and "
                f"{1 - self.range_q:.0%} quantiles coincide at {q.iloc[0]}. "
                "A continuous node needs a spread of values; a level index "
                "needs OrdinalNode()."
            )
        self.set_range(q.iloc[0], q.iloc[1])

    def log_prob(self, theta: Tensor, shift: Tensor, x: Tensor) -> Tensor:
        """Give ``log p(x)`` per row: a logistic latent through the transform."""
        z0, ladj = self.forward(theta, x)
        return logistic_log_prob(z0 + shift) + ladj

    def sample(self, theta: Tensor, shift: Tensor, u: Tensor) -> Tensor:
        """Push the latent ``u`` forward to an observed value."""
        return self.inverse(theta, u - shift)

    def abduct(self, theta: Tensor, shift: Tensor, x: Tensor, generator=None) -> Tensor:
        """Give the exact latent of ``x``; ``generator`` is unused."""
        return self.forward(theta, x)[0] + shift

    def dl_ds(self, theta: Tensor, shift: Tensor, x: Tensor) -> Tensor:
        r"""Give $\partial \ell_i / \partial s_i$ per row (`docs/scores.md`)."""
        z0, _ = self.forward(theta, x)
        return 1.0 - 2.0 * torch.sigmoid(z0 + shift)

    def set_range(self, xmin: float, xmax: float) -> None:
        """Set the data range that maps onto the pre-scaled domain.

        The flow's calibration calls this once with the train
        ``range_q``/``1 - range_q`` quantiles (default 5%/95%; ``range_q=0``
        is the min/max).

        Parameters
        ----------
        xmin, xmax : float
            The range ends. They map to ``-B`` and ``+B``.
        """
        self.xmin.fill_(float(xmin))
        self.xmax.fill_(float(xmax))

    def _scale(self, x: Tensor) -> Tensor:
        return (x - self.xmin) / (self.xmax - self.xmin) * (2 * BOUND) - BOUND

    def _unscale(self, t: Tensor) -> Tensor:
        return (t + BOUND) / (2 * BOUND) * (self.xmax - self.xmin) + self.xmin

    def forward(self, theta: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
        """Map observed values to the latent scale, before the shift.

        Parameters
        ----------
        theta : Tensor
            Transform parameters, shape ``(n, P)``.
        x : Tensor
            Observed values in original units, shape ``(n,)``.

        Returns
        -------
        tuple[Tensor, Tensor]
            The pre-shift latent ``z0`` and the log absolute Jacobian
            ``log|dz0/dx|``, both shape ``(n,)``.
        """
        z0, ladj = self._build(theta).call_and_ladj(self._scale(x))
        log_scale = torch.log(self.xmin.new_tensor(2.0 * BOUND))
        return z0, ladj + (log_scale - torch.log(self.xmax - self.xmin))

    def inverse(self, theta: Tensor, z0: Tensor) -> Tensor:
        """Map pre-shift latents back to original units.

        The inverse is zuko's own: bisection inside the bound, closed form
        (linear or identity, per transform) outside it.

        Parameters
        ----------
        theta : Tensor
            Transform parameters, shape ``(n, P)``.
        z0 : Tensor
            Pre-shift latents, shape ``(n,)``.

        Returns
        -------
        Tensor
            The values in original units, shape ``(n,)``.
        """
        with torch.no_grad():
            t = self._build(theta).inv(z0)
        return self._unscale(t)


# %% public classes --------------------------------------------------------------------
class Bernstein(_ScaledUT):
    """TRAM-style Bernstein polynomial transform (zuko ``BernsteinTransform``).

    Parameters
    ----------
    n_coeffs : int, optional
        Number of unconstrained coefficients, by default 20. The polynomial
        has degree ``n_coeffs + 1`` (tram's ``order``).
    range_q : float, optional
        Domain quantile level, see ``_ScaledUT``.
    """

    def __init__(self, n_coeffs: int = 20, range_q: float = RANGE_Q):
        super().__init__(range_q)
        self.n_params = n_coeffs

    def _build(self, theta: Tensor):
        return BernsteinTransform(theta, bound=BOUND)

    def marginal_init_theta(self, column: np.ndarray | None) -> Tensor:
        r"""Give the unconstrained Bernstein coefficients of the marginal start.

        With ``column`` the control points follow the node's **empirical
        marginal**: control point $k$ is $\operatorname{logit} \hat F(y_k)$ at the
        value $y_k$ sitting at $k/\text{order}$ of the pre-scaled domain, so
        the polynomial starts as the Bernstein approximation of
        $\operatorname{logit} \hat F(y)$. Without it the control points are
        equally spaced, the plain linear map from the pre-scaled domain
        $[-B, B]$ onto $[\operatorname{logit} q, \operatorname{logit}(1-q)]$ with
        $q$ = ``range_q``.

        Parameters
        ----------
        column : numpy.ndarray | None, optional
            The node's raw training column. ``None`` gives the linear map,
            which needs no data.

        Raises
        ------
        ValueError
            With ``range_q=0``: the domain ends are the data min/max, whose
            latent quantile target $\operatorname{logit} 0$ is undefined. Skip
            ``marginal_init`` for a min-max-domain model.

        Returns
        -------
        Tensor
            The coefficients, shape ``(n_params,)``.

        Notes
        -----
        The unconstrained coefficients come from inverting zuko's
        ``BernsteinTransform._constrain_theta`` (a cumsum of softplus
        differences with the first two and the last two control points tied,
        hence the two averaged pairs below).
        """
        n = self.n_params
        if self.range_q == 0:
            raise ValueError(
                "the marginal start maps the domain ends onto the latent "
                "range_q quantiles, and logit(0) is undefined; a "
                "range_q=0 (min-max domain) model has no marginal start; "
                "fit it with marginal_init=False"
            )
        points = self._init_control_points(column, n + 1)
        diffs = np.maximum(np.diff(points), _CDF_EPS)
        first, last = diffs[:2].mean(), diffs[-2:].mean()
        diffs[:2], diffs[-2:] = first, last
        shift = math.log(2.0) * n / 2.0
        theta = np.concatenate([[points[0] + shift], np.log(np.expm1(diffs[1:n]))])
        return torch.as_tensor(theta, dtype=self.xmin.dtype, device=self.xmin.device)

    def _init_control_points(self, column: np.ndarray | None, order: int) -> np.ndarray:
        r"""Give the ``order + 1`` target control points of the marginal start.

        $\operatorname{logit}$ of the empirical CDF at the equally spaced domain values
        when a column is given, an equally spaced ramp from ``a`` to ``-a``
        otherwise. Below order 4 the two tied control-point pairs overlap, and
        only the ramp keeps them tied, so it ignores the column there.
        """
        q = self.range_q
        a = math.log(q) - math.log(1.0 - q)
        lo, hi = float(self.xmin), float(self.xmax)
        u = np.arange(order + 1) / order
        if column is None or order < 4 or hi <= lo:
            return a + u * (-2.0 * a)
        values = np.sort(np.asarray(column, dtype=float))
        cdf = np.searchsorted(values, lo + u * (hi - lo), side="right") / values.size
        cdf = np.clip(cdf, _CDF_EPS, 1 - _CDF_EPS)
        return np.log(cdf) - np.log1p(-cdf)


class Spline(_ScaledUT):
    """Monotone rational-quadratic spline (zuko ``MonotonicRQSTransform``).

    Parameters
    ----------
    bins : int, optional
        Number of spline bins, by default 8.
    range_q : float, optional
        Domain quantile level, see ``_ScaledUT``.
    """

    def __init__(self, bins: int = 8, range_q: float = RANGE_Q):
        super().__init__(range_q)
        self.bins = bins
        self.n_params = 3 * bins - 1

    def _build(self, theta: Tensor):
        K = self.bins
        widths, heights, derivs = torch.split(theta, (K, K, K - 1), dim=-1)
        return MonotonicRQSTransform(widths, heights, derivs, bound=BOUND)


class Affine(_ScaledUT):
    """Monotone affine transform: the node-conditional is a logistic GLM.

    Parameters
    ----------
    range_q : float, optional
        Domain quantile level, see ``_ScaledUT``.
    """

    n_params = 2

    def _build(self, theta: Tensor):
        return MonotonicAffineTransform(theta[..., 0], theta[..., 1])


class OrdinalCutpoints(torch.nn.Module):
    """The likelihood of an ordinal node: increasing cutpoints of a logistic latent.

    It has the members of the continuous transforms that a node calls:
    ``n_params``, ``calibrate``, ``log_prob``, ``sample``, ``abduct``,
    ``dl_ds`` and ``marginal_init_theta``. It holds no state.

    Parameters
    ----------
    levels : int
        Number of ordered classes.
    """

    def __init__(self, levels: int):
        super().__init__()
        self.levels = levels
        self.n_params = levels - 1

    def calibrate(self, column) -> None:
        """Take nothing from the training column: cutpoints need no domain."""

    def log_prob(self, theta: Tensor, shift: Tensor, x: Tensor) -> Tensor:
        """Give ``log P(x)`` per row, in log space."""
        return ordinal_log_prob(theta, shift, x)

    def sample(self, theta: Tensor, shift: Tensor, u: Tensor) -> Tensor:
        """Give the level of the latent ``u``."""
        return ordinal_sample(theta, shift, u)

    def abduct(self, theta: Tensor, shift: Tensor, x: Tensor, generator=None) -> Tensor:
        """Draw the latent of ``x`` from the truncated logistic."""
        return ordinal_abduct(theta, shift, x, generator=generator)

    def dl_ds(self, theta: Tensor, shift: Tensor, x: Tensor) -> Tensor:
        r"""Give $\partial \ell_i / \partial s_i$ per row (`docs/scores.md`)."""
        lower, upper = ordinal_bounds(theta, shift, x)
        sl, su = torch.sigmoid(lower), torch.sigmoid(upper)
        return (sl * (1 - sl) - su * (1 - su)) / (su - sl)

    def marginal_init_theta(self, column: np.ndarray) -> Tensor:
        """Give the cutpoints of the empirical class log-odds of ``column``."""
        counts = np.bincount(column.astype(np.int64), minlength=self.levels)
        return ordinal_marginal_init_theta(counts)


class InputTransform(torch.nn.Module):
    """The base of the input transforms: how a network reads a node's column.

    ``fit`` freezes the statistics from the encoded training column once, at
    the calibration; ``forward`` applies them to a batch. Both get the
    column as ``(n, width)`` in the model dtype. A subclass keeps its
    statistics as buffers, so they ride in the state dict. A transform
    without statistics overrides ``forward`` only.
    """

    def fit(self, column: Tensor) -> None:
        """Take nothing from the training column."""


class MinMax(InputTransform):
    """Map the training range of each column onto ``[0, 1]``."""

    def __init__(self):
        super().__init__()
        self.register_buffer("lo", torch.zeros(1))
        self.register_buffer("hi", torch.ones(1))

    def fit(self, column: Tensor) -> None:
        """Freeze the training minimum and maximum."""
        self.lo.copy_(column.min(0).values)
        self.hi.copy_(column.max(0).values)

    def forward(self, x: Tensor) -> Tensor:
        """Give ``(x - lo) / (hi - lo)``."""
        return (x - self.lo) / (self.hi - self.lo)


class Standardize(InputTransform):
    """Give each column the training mean 0 and the training standard deviation 1."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1))
        self.register_buffer("std", torch.ones(1))

    def fit(self, column: Tensor) -> None:
        """Freeze the training mean and standard deviation."""
        self.mean.copy_(column.mean(0))
        self.std.copy_(column.std(0))

    def forward(self, x: Tensor) -> Tensor:
        """Give ``(x - mean) / std``."""
        return (x - self.mean) / self.std
