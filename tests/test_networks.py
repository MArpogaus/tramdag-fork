"""The shipped network class: ``tramdag.networks.MLP``.

``MLP`` is the network that every built-in term builds unless its spec names
another class. Its layer order is pinned: the state-dict paths and the seeded
RNG stream depend on it.
"""

# %% imports ---------------------------------------------------------------------------
import pytest
import torch
from torch import nn

from tramdag.networks import ACTIVATIONS, MLP


# %% public functions ------------------------------------------------------------------
def test_mlp_builds_the_pinned_layer_order():
    """Hidden layers each get an optional batch norm and the activation; the
    output layer has no bias.
    """
    net = MLP(3, 2, (4, 5), "tanh", True)
    kinds = [type(m) for m in net]
    assert kinds == [
        nn.Linear,
        nn.BatchNorm1d,
        nn.Tanh,
        nn.Linear,
        nn.BatchNorm1d,
        nn.Tanh,
        nn.Linear,
    ]
    assert (net[0].in_features, net[-1].out_features) == (3, 2)
    assert net[-1].bias is None
    assert [type(m) for m in MLP(3, 1, (), "relu", False)] == [nn.Linear]


def test_mlp_zero_output_zeroes_the_last_layer_only():
    net = MLP(2, 1, (4,), "relu", False)
    first = net[0].weight.clone()
    net.zero_output()
    assert torch.equal(net[-1].weight, torch.zeros_like(net[-1].weight))
    assert torch.equal(net[0].weight, first)


def test_mlp_refuses_an_unknown_activation_by_name():
    with pytest.raises(ValueError, match=r"unknown activation 'gelu'.*relu"):
        MLP(2, 1, (4,), "gelu", False)
    assert sorted(ACTIVATIONS) == ["relu", "sigmoid", "tanh"]
