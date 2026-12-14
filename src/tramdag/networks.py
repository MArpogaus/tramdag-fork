"""The shipped network classes of the term networks: ``MLP`` and ``CNN``.

A term that takes a network builds it as ``net(n_in, n_out, **net_kwargs)``.
``MLP`` is the class every built-in term builds by default. ``CNN`` reads the
parents and one image source. ``ACTIVATIONS`` maps the activation names that
``MLP`` takes to their ``torch.nn`` classes.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import torch
from torch import Tensor, nn

# %% global variables ------------------------------------------------------------------
__all__ = ["ACTIVATIONS", "CNN", "MLP"]

ACTIVATIONS = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}


# %% public classes --------------------------------------------------------------------
class MLP(nn.Sequential):
    """A stack of hidden layers and a bias-free output layer.

    Each hidden layer of ``units`` is followed by ``activation``. With
    ``batch_norm`` a ``BatchNorm1d`` sits between each hidden layer and its
    activation. The output layer has no bias; for the intercept network that
    is deviation D3 in docs/paper-replication.md. The layers are built in this
    fixed order, so the state-dict paths (``net.0.weight``) and the seeded RNG
    stream stay stable.

    Parameters
    ----------
    n_in : int
        Input width.
    n_out : int
        Output width.
    units : tuple[int, ...], optional
        Hidden layer widths; empty for one linear layer. By default
        ``(64, 128, 64)``.
    activation : str, optional
        Key of ``ACTIVATIONS``, by default ``"relu"``.
    batch_norm : bool, optional
        Normalize each hidden layer before its activation. It needs more than
        one row per batch, and the fitted function depends on the training
        batch statistics, so inference runs in ``eval()`` mode. Off by
        default.

    Raises
    ------
    ValueError
        If ``activation`` is not a key of ``ACTIVATIONS``.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        units: tuple[int, ...] = (64, 128, 64),
        activation: str = "relu",
        batch_norm: bool = False,
    ):
        if activation not in ACTIVATIONS:
            raise ValueError(
                f"unknown activation {activation!r}; "
                f"choose one of {sorted(ACTIVATIONS)}"
            )
        layers: list[nn.Module] = []
        width = n_in
        for u in units:
            layers.append(nn.Linear(width, u))
            if batch_norm:
                layers.append(nn.BatchNorm1d(u))
            layers.append(ACTIVATIONS[activation]())
            width = u
        super().__init__(*layers, nn.Linear(width, n_out, bias=False))

    def zero_output(self) -> None:
        """Zero the output layer, so the network starts at 0 for every input."""
        nn.init.zeros_(self[-1].weight)


class CNN(nn.Module):
    """Convolution blocks over one image, then a bias-free linear head.

    Each block is a convolution with ``kernel_size`` and same padding,
    followed by a ``ReLU``. Global average pooling over the image axes
    takes an image of any size. The head reads the pooled features joined
    with the parents ``x``. The layers are built in this fixed order: the
    blocks in ``convs``, then ``head``.

    Parameters
    ----------
    n_in : int
        Width of the parents ``x``.
    n_out : int
        Output width.
    channels : tuple[int, ...], optional
        Output channels of each convolution block, by default ``(8, 16)``.
    kernel_size : int, optional
        Kernel size of every convolution, by default 3.
    dims : int, optional
        Number of image axes: 2 for an image, 3 for a volume, by default 2.
    in_channels : int, optional
        Channels of the image, by default 1.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        channels: tuple[int, ...] = (8, 16),
        kernel_size: int = 3,
        dims: int = 2,
        in_channels: int = 1,
    ):
        super().__init__()
        conv = getattr(nn, f"Conv{dims}d")
        layers: list[nn.Module] = []
        width = in_channels
        for c in channels:
            layers += [conv(width, c, kernel_size, padding="same"), nn.ReLU()]
            width = c
        self.dims = dims
        self.convs = nn.Sequential(*layers)
        self.head = nn.Linear(width + n_in, n_out, bias=False)

    def forward(self, x: Tensor, image: Tensor) -> Tensor:
        """Give ``(n, n_out)`` from the parents ``(n, n_in)`` and one image.

        The image has the shape ``(n, channels, *axes)``. With one channel,
        ``(n, *axes)`` also works: the network adds the channel axis.
        """
        if image.ndim == self.dims + 1:
            image = image.unsqueeze(1)
        pooled = self.convs(image).mean(dim=tuple(range(2, image.ndim)))
        return self.head(torch.cat([pooled, x], dim=1))

    def zero_output(self) -> None:
        """Zero the head, so the network starts at 0 for every input."""
        nn.init.zeros_(self.head.weight)
