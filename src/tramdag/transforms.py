r"""Univariate transforms for CausalFlowDAG nodes.

Each continuous node carries a monotone 1-D transform ``h`` (zuko-backed) that maps
the observed value to the latent scale; ordinal nodes carry a cutpoint ("ordered
logit") transform. Together with the additive shift terms they form one triangular
flow from the standard-logistic latent to the observed variables.

- continuous: $u = h(x) + s(\mathrm{pa})$ with $h$ Bernstein / RQ-spline / affine
  on the value range scaled from the train ``range_q`` quantiles to $[-B, B]$.
- ordinal: $P(Y \le k) = \sigma(\vartheta_k - s(\mathrm{pa}))$ with increasing
  cutpoints $\vartheta$.

``docs/model.md`` is the guide to both.

Notes
-----
``BOUND`` is the half-width $B$ of the pre-scaled domain. It is fixed, because the
quantile pre-map makes one domain work for any data scale.

``RANGE_Q`` is the quantile level of the range pre-map. The flow calibration scales
the train ``q``/``1 - q`` quantiles onto $[-B, B]$. ``marginal_init_theta`` maps that
domain onto the latent ``q``/``1 - q`` quantiles. Both must use the same level,
because they calibrate each other only then.

``_CDF_EPS`` has two uses in the marginal starts. As a floor on an empirical CDF
value, it bounds the initial cutpoints at about $\pm\operatorname{logit}(10^{-3})
\approx \pm 6.9$. An empty class or a saturated tail then starts implausible but
finite. As a floor on the latent-scale gap between two neighbouring cutpoints or
Bernstein control points, it keeps the sequence strictly increasing. The softplus
inverse needs this.

``_U_EPS`` is the clamp margin of the uniform draw in ``sample_logistic``. The
value ``1e-7`` keeps ``u`` off 0 and 1 at float32 resolution. It caps $|z|$ at about
16.1, which is past any latent that a fitted shift reaches.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import Tensor
from zuko.transforms import (
    BernsteinTransform,
    MonotonicAffineTransform,
    MonotonicRQSTransform,
)

# %% global variables ------------------------------------------------------------------
__all__ = [
    "AffineUT",
    "BernsteinUT",
    "SplineUT",
    "logistic_icdf",
    "logistic_log_prob",
    "make_univariate_transform",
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

    ``scores.py`` reads these bounds to form the latent-scale derivative.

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
    neg_inf = torch.full(
        (n, 1), -torch.inf, device=theta_tilde.device, dtype=theta_tilde.dtype
    )
    pos_inf = torch.full(
        (n, 1), torch.inf, device=theta_tilde.device, dtype=theta_tilde.dtype
    )
    first = theta_tilde[:, :1]
    rest = first + torch.cumsum(torch.exp(theta_tilde[:, 1:]), dim=1)
    return torch.cat([neg_inf, first, rest, pos_inf], dim=1)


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
    tt = np.empty_like(c)
    tt[0] = c[0]
    tt[1:] = np.log(diffs)
    return torch.as_tensor(tt)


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
    ls = torch.nn.functional.logsigmoid
    flip = upper + lower > 0
    a = torch.where(flip, -upper, lower)
    b = torch.where(flip, -lower, upper)
    return ls(b) + _log1mexp((ls(a) - ls(b)).clamp(max=-1e-7))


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
    return -z - 2.0 * torch.nn.functional.softplus(-z)


def logistic_icdf(u: Tensor) -> Tensor:
    """Give the standard logistic quantile at probability ``u``, same shape.

    ``u`` is clamped off 0 and 1 by ``_U_EPS``.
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


def make_univariate_transform(name: str, **kwargs) -> _ScaledUT:
    """Build a scaled univariate transform by name.

    Parameters
    ----------
    name : str
        One of ``"bernstein"``, ``"spline"``, ``"affine"``.
    **kwargs
        Passed to the transform class.

    Returns
    -------
    _ScaledUT
        The transform.

    Raises
    ------
    ValueError
        If ``name`` is not one of the three.
    """
    if name not in _TRANSFORMS:
        raise ValueError(
            f"unknown transform {name!r}; choose one of {sorted(_TRANSFORMS)}"
        )
    return _TRANSFORMS[name](**kwargs)


# %% private classes -------------------------------------------------------------------
class _ScaledUT(torch.nn.Module, ABC):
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
        ``RANGE_Q`` (5%/95%); ``0.0`` maps the data min/max. An intercept
        option: ``SI(transform_kwargs={"range_q": 0.0})``.
    """

    def __init__(self, range_q: float = RANGE_Q):
        super().__init__()
        if not 0.0 <= range_q < 0.5:
            raise ValueError(f"range_q must be in [0, 0.5), got {range_q!r}")
        self.range_q = range_q
        self.bound = BOUND
        self.register_buffer("xmin", torch.tensor(0.0))
        self.register_buffer("xmax", torch.tensor(1.0))

    def marginal_init_theta(self, column: np.ndarray | None) -> Tensor | None:
        """Give the calibrated marginal start, or ``None`` for no such start.

        ``BernsteinUT`` overrides with its empirical-marginal start; a
        spline or affine transform has none and silently skips the
        marginal init.

        Parameters
        ----------
        column : numpy.ndarray | None
            The node's raw training column. ``None`` asks for the
            data-free start.
        """
        return None

    @property
    @abstractmethod
    def n_params(self) -> int:
        """Number of unconstrained parameters the transform takes."""

    @abstractmethod
    def _build(self, theta: Tensor):
        """Give the zuko transform on ``[-B, B]`` for one batch of ``theta``."""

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
        return (x - self.xmin) / (self.xmax - self.xmin) * (2 * self.bound) - self.bound

    def _unscale(self, t: Tensor) -> Tensor:
        return (t + self.bound) / (2 * self.bound) * (self.xmax - self.xmin) + self.xmin

    @property
    def _log_dt_dx(self) -> Tensor:
        two_b = torch.as_tensor(
            2.0 * self.bound, dtype=self.xmin.dtype, device=self.xmin.device
        )
        return torch.log(two_b) - torch.log(self.xmax - self.xmin)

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
        t = self._scale(x)
        T = self._build(theta)
        z0, ladj = T.call_and_ladj(t)
        return z0, ladj + self._log_dt_dx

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
class BernsteinUT(_ScaledUT):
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
        self._n = n_coeffs

    @property
    def n_params(self) -> int:
        """int: number of transform parameters this transform needs."""
        return self._n

    def _build(self, theta: Tensor):
        return BernsteinTransform(theta, bound=self.bound)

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
        n = self._n
        if self.range_q == 0:
            raise ValueError(
                "the marginal start maps the domain ends onto the latent "
                "range_q quantiles, and logit(0) is undefined; a "
                "range_q=0 (min-max domain) model has no marginal start; "
                "fit it with marginal_init=False"
            )
        order = n + 1
        points = self._init_control_points(column if n >= 3 else None, order)
        diffs = np.maximum(np.diff(points), _CDF_EPS)
        first, last = diffs[:2].mean(), diffs[-2:].mean()
        diffs[:2], diffs[-2:] = first, last
        shift = math.log(2.0) * n / 2.0
        theta = np.empty(n)
        theta[0] = points[0] + shift
        theta[1:] = np.log(np.expm1(diffs[1:n]))
        return torch.as_tensor(theta, dtype=self.xmin.dtype, device=self.xmin.device)

    def _init_control_points(self, column: np.ndarray | None, order: int) -> np.ndarray:
        r"""Give the ``order + 1`` target control points of the marginal start.

        $\operatorname{logit}$ of the empirical CDF at the equally spaced domain values
        when a column is given, an equally spaced ramp from ``a`` to ``-a``
        otherwise.
        """
        q = self.range_q
        a = math.log(q) - math.log(1.0 - q)
        lo, hi = float(self.xmin), float(self.xmax)
        u = np.arange(order + 1) / order
        if column is None or hi <= lo:
            return a + u * (-2.0 * a)
        values = np.sort(np.asarray(column, dtype=float))
        cdf = np.searchsorted(values, lo + u * (hi - lo), side="right") / values.size
        cdf = np.clip(cdf, _CDF_EPS, 1 - _CDF_EPS)
        return np.log(cdf) - np.log1p(-cdf)


class SplineUT(_ScaledUT):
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

    @property
    def n_params(self) -> int:
        """int: number of transform parameters this transform needs."""
        return 3 * self.bins - 1

    def _build(self, theta: Tensor):
        K = self.bins
        widths, heights, derivs = (
            theta[..., :K],
            theta[..., K : 2 * K],
            theta[..., 2 * K :],
        )
        return MonotonicRQSTransform(widths, heights, derivs, bound=self.bound)


class AffineUT(_ScaledUT):
    """Monotone affine transform: the node-conditional is a logistic GLM.

    Parameters
    ----------
    range_q : float, optional
        Domain quantile level, see ``_ScaledUT``.
    """

    @property
    def n_params(self) -> int:
        """int: number of transform parameters this transform needs."""
        return 2

    def _build(self, theta: Tensor):
        return MonotonicAffineTransform(theta[..., 0], theta[..., 1])


_TRANSFORMS = {"bernstein": BernsteinUT, "spline": SplineUT, "affine": AffineUT}
