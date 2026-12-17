"""One line that says what the module holds.

One short paragraph: what the module is for and which guide in ``docs/``
explains the background. No examples here; they live in the notebooks.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import torch
from torch import Tensor, nn

from .utils import PlainData, resolve_name

# %% global variables ------------------------------------------------------------------
__all__ = ["Example", "ExampleSpec", "compute_example"]

LIMIT = 10.0


# %% private functions -----------------------------------------------------------------
def _check_width(x: Tensor, width: int) -> None:
    """Raise when ``x`` does not have ``width`` columns."""
    if x.shape[1] != width:
        raise ValueError(f"expected {width} columns, got {x.shape[1]!r}")


# %% public functions ------------------------------------------------------------------
def compute_example(x: Tensor, scale: float = 1.0) -> Tensor:
    """Give ``x`` times ``scale``.

    Parameters
    ----------
    x : Tensor
        The input, shape ``(n, width)``.
    scale : float, optional
        The factor, by default 1.0.

    Returns
    -------
    Tensor
        The scaled input, same shape.
    """
    return x * scale


# %% private classes -------------------------------------------------------------------
class _Base(nn.Module):
    """Hold the behaviour that every example shares; subclasses override hooks."""

    def calibrate(self, x: Tensor) -> None:
        """Take nothing from the training data."""

    def forward(self, x: Tensor) -> Tensor:
        """Give ``x`` unchanged."""
        return x


# %% public classes --------------------------------------------------------------------
class ExampleSpec(PlainData):
    """Plain data that the user writes: options only, no state.

    Parameters
    ----------
    width : int
        Number of input columns.
    transform : type | str, optional
        A class, its name in ``tramdag.transforms`` or an import path
        ([`resolve_name`][tramdag.utils.resolve_name]), by default ``None``.
    """

    def __init__(self, width: int, transform: type | str | None = None):
        self.width = int(width)
        self.transform = resolve_name(transform, "tramdag.transforms")


class Example(_Base):
    """Runtime state built from a spec: weights and frozen statistics.

    Parameters
    ----------
    spec : ExampleSpec
        The options.

    Raises
    ------
    ValueError
        If a calibration column has the wrong width.
    """

    def __init__(self, spec: ExampleSpec):
        super().__init__()
        self.width = spec.width
        self.register_buffer("mean", torch.zeros(spec.width))

    def calibrate(self, x: Tensor) -> None:
        """Freeze the column means of the training rows ``x``."""
        _check_width(x, self.width)
        self.mean.copy_(x.mean(0))

    def forward(self, x: Tensor) -> Tensor:
        """Give ``x`` minus the frozen means."""
        return x - self.mean
