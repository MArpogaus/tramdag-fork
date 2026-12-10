"""The shipped network class of the term networks: ``MLP``.

A term that takes a network builds it as ``net(n_in, n_out, **net_kwargs)``.
``MLP`` is the class every built-in term builds by default. ``ACTIVATIONS``
maps the activation names that ``MLP`` takes to their ``torch.nn`` classes.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

from torch import nn

# %% global variables ------------------------------------------------------------------
__all__ = ["ACTIVATIONS", "MLP"]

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
    units : tuple[int, ...]
        Hidden layer widths; empty for one linear layer.
    activation : str
        Key of ``ACTIVATIONS``.
    batch_norm : bool
        Normalize each hidden layer before its activation. It needs more than
        one row per batch, and the fitted function depends on the training
        batch statistics, so inference runs in ``eval()`` mode.

    Raises
    ------
    ValueError
        If ``activation`` is not a key of ``ACTIVATIONS``.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        units: tuple[int, ...],
        activation: str,
        batch_norm: bool,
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
