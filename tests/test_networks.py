"""The term networks: the shipped ``MLP`` and the ``net=`` contract.

``MLP`` is the network that every built-in term builds unless its spec names
another class. Its layer order is pinned: the state-dict paths and the seeded
RNG stream depend on it. Any ``nn.Module`` class can take its place.
"""

# %% imports ---------------------------------------------------------------------------
import copy
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch import nn

from tramdag import CI, CS, LS, VC, CausalFlowDAG, ContinuousNode, I
from tramdag.networks import ACTIVATIONS, MLP
from tramdag.spec import spec_from_dict, spec_to_dict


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


def test_a_user_network_round_trips_with_nested_net_kwargs(tmp_path):
    """A module-level user class and nested options survive YAML, deepcopy,
    pickle, a checkpoint and strict loading with equality.
    """
    spec = _user_spec()
    term = spec["y"].terms[1]
    assert term.net is _ResMLP
    assert term.net_kwargs == {"depth": 2, "widths": ((4, 4), (3,)), "act": "tanh"}
    wire = yaml.safe_load(yaml.dump(spec_to_dict(spec)))
    assert wire["y"]["terms"][1]["options"]["net"] == f"{__name__}._ResMLP"
    assert spec_from_dict(wire, strict=True) == spec
    assert copy.deepcopy(spec) == spec
    assert pickle.loads(pickle.dumps(spec)) == spec
    flow = CausalFlowDAG(spec, seed=0)
    assert flow.nodes["y"].shifts["a"].net.seen == {
        "depth": 2,
        "widths": ((4, 4), (3,)),
        "act": "tanh",
    }
    flow.save(tmp_path / "m.pt")
    assert CausalFlowDAG.load(tmp_path / "m.pt").spec == spec


def test_a_tabular_user_network_fits():
    """A user network with its own keyword arguments fits as any term."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=400)
    df = pd.DataFrame({"a": a, "y": np.sin(a) + rng.logistic(size=400) / 4})
    flow = CausalFlowDAG(_user_spec(), seed=0)
    before = flow.nll(df)["y"]
    flow.fit(df, epochs=30, batch_size=400, seed=0)
    assert flow.nll(df)["y"] < before


def test_cs_with_a_bias_free_linear_net_is_ls():
    """``CS(net=nn.Linear)`` without bias fits the same model as ``LS``."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=50), "y": rng.normal(size=50)})
    ls = CausalFlowDAG({"x": ContinuousNode(), "y": ContinuousNode(LS("x"))}, seed=0)
    cs_term = CS("x", net=nn.Linear, net_kwargs={"bias": False})
    cs = CausalFlowDAG({"x": ContinuousNode(), "y": ContinuousNode(cs_term)}, seed=0)
    cs.load_state_dict(
        {k.replace("fc.", "net."): v for k, v in ls.state_dict().items()}
    )
    assert np.array_equal(cs.log_prob(df), ls.log_prob(df))


@pytest.mark.parametrize(
    ("net", "error", "match"),
    [
        (MLP(1, 1, (), "relu", False), TypeError, "net takes an nn.Module class"),
        (lambda n_in, n_out: None, TypeError, "net takes an nn.Module class"),
        (dict, TypeError, "net takes an nn.Module class"),
        ("builtins.range", TypeError, "net 'builtins.range' is not an nn.Module"),
        ("MLP", ValueError, "net 'MLP' does not import.*tramdag.networks.MLP"),
        ("tramdag.networks.Nope", ValueError, "does not import.*Nope"),
    ],
)
def test_net_takes_an_nn_module_class_or_its_path(net, error, match):
    with pytest.raises(error, match=match):
        CS("a", net=net)


def test_a_failing_import_of_a_net_names_its_cause(tmp_path, monkeypatch):
    """The error names the import error inside the user's package."""
    pkg = tmp_path / "netpkg_broken"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "nets.py").write_text("import a_missing_dependency_xyz\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ValueError, match="No module named 'a_missing_dependency_xyz'"):
        CS("a", net="netpkg_broken.nets.Net")


@pytest.mark.parametrize(
    ("make", "key"),
    [
        (lambda: CS("a", net=_Wide), "a"),
        (lambda: CI("a", net=_Wide), "intercept"),
        (lambda: CI("a", "b", allow_interaction=False, net=_Wide), "intercept"),
        (lambda: VC("a", t="b", net=_WideZero), "b"),
    ],
)
def test_a_network_of_the_wrong_output_shape_raises(make, key):
    spec = {"a": ContinuousNode(), "b": ContinuousNode(), "y": ContinuousNode(make())}
    flow = CausalFlowDAG(spec, seed=0)
    df = pd.DataFrame({"a": [0.1, 0.2], "b": [0.3, 0.4], "y": [0.5, 0.6]})
    with pytest.raises(ValueError, match=rf"term '{key}': the network returned shape"):
        flow.log_prob(df)


def test_the_output_shape_error_names_the_network_class():
    spec = {"a": ContinuousNode(), "y": ContinuousNode(CS("a", net=_Wide))}
    flow = CausalFlowDAG(spec, seed=0)
    df = pd.DataFrame({"a": [0.1, 0.2], "y": [0.5, 0.6]})
    with pytest.raises(ValueError, match="_Wide must return"):
        flow.log_prob(df)


def test_an_unimportable_net_path_says_where_a_class_loads():
    with pytest.raises(ValueError, match="loads only where it is defined"):
        CS("a", net="__main__.NoSuchNet")


def test_zero_shift_networks_needs_zero_output_on_a_cs_net():
    spec = {"a": ContinuousNode(), "y": ContinuousNode(CS("a", net=_Wide))}
    with pytest.raises(AttributeError, match="zero_output"):
        CausalFlowDAG(spec, zero_shift_networks=True)


@pytest.mark.parametrize("init", ["glorot", "normal"])
def test_a_vc_with_a_user_net_starts_at_beta0(init):
    """``post_init`` re-zeroes a user head that ``init`` re-drew."""
    spec = {
        "m": ContinuousNode(),
        "t": ContinuousNode(),
        "y": ContinuousNode(VC("m", t="t", net=_ZeroLinear)),
    }
    flow = CausalFlowDAG(spec, seed=0, init=init)
    df = pd.DataFrame({"m": np.linspace(-2, 2, 9)})
    beta = flow.varying_coefficients(df, "y")
    assert np.array_equal(beta, np.zeros(9, dtype=np.float32))


# %% private functions -----------------------------------------------------------------
def _user_spec():
    return {
        "a": ContinuousNode(),
        "y": ContinuousNode(
            I()
            + CS(
                "a",
                net=_ResMLP,
                net_kwargs={"depth": 2, "widths": [[4, 4], [3]], "act": "tanh"},
            )
        ),
    }


# %% private classes -------------------------------------------------------------------
class _ResMLP(nn.Module):
    """A tabular user network that takes its own keyword arguments."""

    def __init__(self, n_in, n_out, **kwargs):
        super().__init__()
        self.seen = kwargs
        self.body = MLP(n_in, n_out, kwargs["widths"][0], kwargs["act"], False)

    def forward(self, x):
        return self.body(x)


class _Wide(nn.Module):
    """A network that returns one column too many."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.fc = nn.Linear(n_in, n_out + 1)

    def forward(self, x):
        return self.fc(x)


class _WideZero(_Wide):
    def zero_output(self):
        nn.init.zeros_(self.fc.weight)


class _ZeroLinear(nn.Linear):
    """A user head that ``init=`` re-draws, because it is an ``nn.Linear``."""

    def __init__(self, n_in, n_out):
        super().__init__(n_in, n_out, bias=False)

    def zero_output(self):
        nn.init.zeros_(self.weight)
