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

from tramdag import CI, CS, LS, VC, CausalFlowDAG, ContinuousNode, I, ImageSourceNode
from tramdag.networks import ACTIVATIONS, CNN, MLP
from tramdag.spec import spec_from_dict, spec_to_dict


# %% public functions ------------------------------------------------------------------
def test_cnn_recovers_a_known_image_shift(tmp_path):
    """The image shift ``g = 1.5 * mean brightness`` of 30 images comes back
    from a fit with an image source, as the swap difference against image 0.
    """
    rng = np.random.default_rng(0)
    levels = rng.uniform(-1.0, 1.0, 30)
    images = levels[:, None, None] + 0.5 * rng.normal(size=(30, 8, 8))
    np.save(tmp_path / "images.npy", images.astype(np.float32))
    g = 1.5 * images.mean(axis=(1, 2))
    spec = {
        "img_id": ImageSourceNode(tmp_path / "images.npy"),
        "age": ContinuousNode(),
        "y": ContinuousNode(LS("age") + CS("img_id", net=CNN)),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(
        _image_data(3000, 1, g), epochs=150, batch_size=500, learning_rate=1e-2, seed=0
    )
    age = float(flow.ls_coefficients()["y"]["age"][0])
    assert abs(age - 0.05) < 0.01
    rows = pd.DataFrame({"age": 0.0, "y": 0.0, "img_id": np.arange(30)})
    u = flow.abduct(rows)["y"].to_numpy()
    g_hat, truth = u - u[0], g - g[0]
    assert np.abs(g_hat - truth).max() < 0.6
    assert np.corrcoef(g_hat, truth)[0, 1] > 0.95


@pytest.mark.parametrize(
    ("dims", "shape", "kwargs"),
    [
        (2, (5, 7, 9), {}),
        (2, (5, 3, 6, 6), {"in_channels": 3}),
        (3, (5, 4, 4, 4), {"channels": (2,), "kernel_size": 1}),
        (1, (5, 11), {}),
    ],
)
def test_cnn_takes_any_size_and_its_channel_axis(dims, shape, kwargs):
    """Global average pooling takes any image size; one channel needs no axis."""
    net = CNN(2, 3, dims=dims, **kwargs)
    out = net(torch.zeros(5, 2), torch.randn(shape))
    assert out.shape == (5, 3)
    assert net.head.bias is None
    net.zero_output()
    assert torch.equal(net(torch.randn(5, 2), torch.randn(shape)), torch.zeros(5, 3))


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


def test_network_keywords_are_kept_as_written_as_in_the_wire_form():
    """``CS("a", units=[16])`` stores only ``units`` and builds the state dict
    of the wire entry that holds ``net_kwargs``.
    """
    spec = {"a": ContinuousNode(), "y": ContinuousNode(CS("a", units=[16]))}
    assert spec["y"].terms[1].net_kwargs == {"units": (16,)}
    wire = spec_to_dict(spec)
    wire["y"]["terms"][1]["options"] = {"net_kwargs": {"units": [16]}}
    assert spec_from_dict(wire) == spec
    want = CausalFlowDAG(spec, seed=0).state_dict()
    got = CausalFlowDAG(spec_from_dict(wire), seed=0).state_dict()
    assert want.keys() == got.keys()
    assert all(torch.equal(want[k], got[k]) for k in want)


def test_a_wire_entry_with_top_level_network_keywords_loads():
    """An entry that writes ``units`` next to the term options loads, and the
    strict mode still asks for ``net``.
    """
    spec = {"a": ContinuousNode(), "y": ContinuousNode(CS("a", units=[16]))}
    wire = spec_to_dict(spec)
    wire["y"]["terms"][1]["options"] = {"units": [16]}
    assert spec_from_dict(wire) == spec
    with pytest.raises(ValueError, match="omits option 'net'"):
        spec_from_dict(wire, strict=True)


def test_a_network_keyword_reaches_a_user_class():
    assert CS("a", net=CNN, channels=(8, 16)).net_kwargs == {"channels": (8, 16)}
    assert CS("a", net=_ResMLP, anything=1).net_kwargs == {"anything": 1}


def test_a_simple_intercept_refuses_network_keywords():
    with pytest.raises(TypeError, match=r"I term has no network.*\['n_coeffs'\]"):
        I(n_coeffs=31)


@pytest.mark.parametrize(
    "terms",
    [
        lambda: [CI("a", input_tranform="minmax")],
        lambda: [I(), CS("a", input_tranform="minmax")],
        lambda: [I(), VC("a", t="b", unit=(4,))],
        lambda: [I(), CS("a", net=CNN, kernel=3)],
    ],
)
def test_a_keyword_the_net_does_not_take_raises_when_the_flow_builds_it(terms):
    spec = {
        "a": ContinuousNode(),
        "b": ContinuousNode(),
        "y": ContinuousNode(terms()),
    }
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        CausalFlowDAG(spec, seed=0)


def test_a_bare_net_name_names_a_tramdag_network():
    assert CS("a", net="MLP").net is MLP
    assert CS("a", net="CNN").net is CNN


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
    cs_term = CS("x", net=nn.Linear, bias=False)
    cs = CausalFlowDAG({"x": ContinuousNode(), "y": ContinuousNode(cs_term)}, seed=0)
    cs.load_state_dict(
        {k.replace("fc.", "net."): v for k, v in ls.state_dict().items()}
    )
    assert np.array_equal(cs.log_prob(df), ls.log_prob(df))


@pytest.mark.parametrize(
    ("net", "error", "match"),
    [
        (MLP(1, 1, (), "relu", False), TypeError, "net takes a .*Module subclass"),
        (lambda n_in, n_out: None, TypeError, "net takes a .*Module subclass"),
        (dict, TypeError, "net takes a .*Module subclass"),
        ("builtins.range", TypeError, "Module subclass .*got 'builtins.range'"),
        ("torch.nn.Module", TypeError, "Module subclass .*got 'torch.nn.Module'"),
        ("Nope", ValueError, "unknown net 'Nope'.*net class, module.ClassName"),
        ("tramdag.networks.Nope", ValueError, "unknown net .*Nope"),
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
def test_init_redraws_the_mlp_layers_and_keeps_a_user_linear(init):
    spec = {
        "a": ContinuousNode(),
        "b": ContinuousNode(),
        "y": ContinuousNode(CS("a", net=nn.Linear) + CS("b")),
    }
    plain = CausalFlowDAG(spec, seed=0).nodes["y"].shifts
    drawn = CausalFlowDAG(spec, seed=0, init=init).nodes["y"].shifts
    assert torch.equal(drawn["a"].net.weight, plain["a"].net.weight)
    assert not torch.equal(drawn["b"].net[0].weight, plain["b"].net[0].weight)


@pytest.mark.parametrize("init", ["glorot", "normal"])
def test_a_vc_with_a_user_net_starts_at_beta0(init):
    """A user head with ``zero_output`` starts at zero under every ``init``."""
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
def _image_data(n, seed, g):
    r = np.random.default_rng(seed)
    age = r.normal(0.0, 10.0, n)
    img_id = r.integers(len(g), size=n)
    y = r.logistic(size=n) - 0.05 * age - g[img_id]
    return pd.DataFrame({"age": age, "img_id": img_id, "y": y})


def _user_spec():
    return {
        "a": ContinuousNode(),
        "y": ContinuousNode(
            I()
            + CS(
                "a",
                net=_ResMLP,
                depth=2,
                widths=[[4, 4], [3]],
                act="tanh",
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
    """A user head that is an ``nn.Linear`` with ``zero_output``."""

    def __init__(self, n_in, n_out):
        super().__init__(n_in, n_out, bias=False)

    def zero_output(self):
        nn.init.zeros_(self.weight)
