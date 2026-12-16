"""Unit tests for the tramdag causal flow."""

# %% imports ---------------------------------------------------------------------------
import inspect

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tramdag import (
    CI,
    CS,
    LS,
    MLP,
    VC,
    CausalFlowDAG,
    ContinuousNode,
    I,
    Node,
    OrdinalNode,
)
from tramdag.spec import spec_from_dict, spec_to_dict, validate_and_sort
from tramdag.transforms import (
    BOUND,
    Affine,
    Bernstein,
    OrdinalCutpoints,
    Spline,
    logistic_log_prob,
    ordinal_cutpoints,
)

# %% global variables ------------------------------------------------------------------
torch.manual_seed(0)


# %% public functions ------------------------------------------------------------------
@pytest.fixture(scope="module")
def fitted_flow():
    rng = np.random.default_rng(7)
    n = 3000
    x = rng.normal(0, 2, n)
    y_lat = 0.8 * x + rng.logistic(size=n)
    y = np.digitize(y_lat, [-1.0, 0.5, 2.0]).astype(float)
    w = 0.5 * x - 0.3 * y + rng.logistic(size=n)
    df = pd.DataFrame({"X": x, "Y": y, "W": w})
    spec = {
        "X": ContinuousNode(),
        "Y": OrdinalNode(4, LS("X")),
        "W": ContinuousNode(LS("X") + LS("Y")),
    }
    flow = CausalFlowDAG(spec)
    flow.fit(
        df.iloc[:2400],
        epochs=300,
        learning_rate=0.05,
        batch_size=600,
        seed=0,
    )
    return flow, df


@pytest.mark.parametrize("ut", [Bernstein(n_coeffs=12), Spline(bins=6), Affine()])
def test_univariate_roundtrip(ut):
    ut.set_range(-3.0, 7.0)
    n = 200
    theta = torch.randn(n, ut.n_params)
    x = torch.linspace(-6.0, 10.0, n)
    z0, ladj = ut.forward(theta, x)
    assert torch.isfinite(z0).all()
    far = ut.inverse(theta[:2], torch.tensor([-40.0, 60.0]))
    assert torch.isfinite(far).all()
    assert torch.isfinite(ladj).all()
    x_rec = ut.inverse(theta, z0)
    assert torch.allclose(x_rec, x, atol=1e-3), (x_rec - x).abs().max()


def test_ordinal_log_prob_matches_pmf():
    theta = torch.randn(128, 6)
    shift = torch.randn(128)
    y = torch.randint(0, 7, (128,)).float()
    lp = OrdinalCutpoints(7).log_prob(theta, shift, y)
    p = OrdinalCutpoints(7).pmf(theta, shift)[torch.arange(128), y.long()]
    ok = p > 1e-4
    assert ok.sum() > 100
    assert torch.allclose(lp[ok], torch.log(p[ok]), atol=2e-3)


def test_ordinal_log_prob_gradient_survives_saturation():
    """Regression: with raw sigmoid differences a saturated node (|shift| > ~17
    in float32) has exactly-zero gradients and can never recover. The log-space
    form must keep finite, non-zero gradients.
    """
    theta = torch.zeros(8, 1, requires_grad=True)
    shift = torch.full((8,), -60.0, requires_grad=True)
    y = torch.ones(8)
    lp = OrdinalCutpoints(2).log_prob(theta, shift, y)
    assert torch.isfinite(lp).all()
    lp.sum().backward()
    assert torch.isfinite(theta.grad).all()
    assert torch.isfinite(shift.grad).all()
    assert theta.grad.abs().max() > 1e-3
    assert shift.grad.abs().max() > 1e-3


def test_ordinal_cutpoints_increasing_and_pmf_sums_to_one():
    theta = torch.randn(64, 6)
    cuts = ordinal_cutpoints(theta)
    assert (cuts[:, 1:] >= cuts[:, :-1]).all()
    pmf = OrdinalCutpoints(7).pmf(theta, torch.randn(64))
    assert pmf.shape == (64, 7)
    assert (pmf >= 0).all()
    assert torch.allclose(pmf.sum(dim=1), torch.ones(64), atol=1e-5)


def test_topological_order():
    spec = {
        "C": OrdinalNode(3, LS("A") + LS("B")),
        "B": ContinuousNode(CS("A")),
        "A": ContinuousNode(),
    }
    order = validate_and_sort(spec)
    assert order.index("A") < order.index("B") < order.index("C")


def test_pmf_matches_do_sampling(fitted_flow):
    flow, _ = fitted_flow
    grid = pd.DataFrame({"X": [1.5]})
    pmf = flow.pmf(grid, node="Y")[0]
    s = flow.sample(40_000, do={"X": 1.5}, seed=11)
    emp = (
        s["Y"]
        .value_counts(normalize=True)
        .sort_index()
        .reindex(range(4), fill_value=0)
        .values
    )
    assert pmf.sum() == pytest.approx(1.0, abs=1e-5)
    assert np.abs(pmf - emp).max() < 0.02


def test_abduction_roundtrip(fitted_flow):
    flow, df = fitted_flow
    sub = df.iloc[:300]
    u = flow.abduct(sub, seed=5)
    rec = flow.sample(u=u)
    assert np.abs(rec["X"].values - sub["X"].values).max() < 1e-3
    assert np.abs(rec["W"].values - sub["W"].values).max() < 1e-3
    assert (rec["Y"].values == sub["Y"].values).all()


def test_counterfactual_only_changes_descendants(fitted_flow):
    flow, df = fitted_flow
    sub = df.iloc[:300]
    u = flow.abduct(sub, seed=5)
    cf = flow.sample(do={"Y": 3}, u=u)
    assert np.abs(cf["X"].values - sub["X"].values).max() < 1e-3
    assert (cf["Y"].values == 3).all()


def test_log_prob_finite_and_decomposes(fitted_flow):
    flow, df = fitted_flow
    lp = flow.log_prob(df.iloc[:100])
    assert lp.shape == (100,)
    assert np.isfinite(lp).all()
    per_node = flow.nll(df.iloc[:100])
    assert set(per_node) == {"X", "Y", "W"}
    assert float(-lp.mean()) == pytest.approx(sum(per_node.values()), abs=1e-4)


def test_save_load_roundtrip(tmp_path, fitted_flow):
    flow, df = fitted_flow
    p = tmp_path / "flow.pt"
    flow.save(p)
    flow2 = CausalFlowDAG.load(p)
    lp1 = flow.log_prob(df.iloc[:50])
    lp2 = flow2.log_prob(df.iloc[:50])
    assert np.allclose(lp1, lp2, atol=1e-6)


def test_ls_node_equals_proportional_odds():
    """An all-ls ordinal node is exactly a proportional-odds model: the SGD fit
    must agree with the statsmodels MLE (same data) in coefficients and PMFs.
    """
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    rng = np.random.default_rng(42)
    n = 4000
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    lat = 1.2 * x1 - 0.7 * x2 + rng.logistic(size=n)
    y = np.digitize(lat, [-1.0, 0.0, 1.5]).astype(float)
    df = pd.DataFrame({"X1": x1, "X2": x2, "Y": y})

    spec = {
        "X1": ContinuousNode(I(transform="Affine")),
        "X2": ContinuousNode(I(transform="Affine")),
        "Y": OrdinalNode(4, LS("X1") + LS("X2")),
    }
    flow = CausalFlowDAG(spec)
    flow.fit(df, epochs=400, learning_rate=0.05, batch_size=1000, seed=1)

    res = OrderedModel(df["Y"].astype(int), df[["X1", "X2"]], distr="logit").fit(
        method="bfgs", disp=False
    )

    coefs = flow.ls_coefficients()["Y"]
    w1, w2 = float(coefs["X1"][0]), float(coefs["X2"][0])
    assert w1 == pytest.approx(res.params["X1"], abs=0.05)
    assert w2 == pytest.approx(res.params["X2"], abs=0.05)

    pmf_flow = flow.pmf(df.iloc[:500], node="Y")
    pmf_sm = res.model.predict(
        res.params, exog=df[["X1", "X2"]].values[:500], which="prob"
    )
    assert np.abs(pmf_flow - pmf_sm).max() < 0.01


def test_affine_zero_theta_is_the_logistic_density():
    """A closed-form anchor for the continuous path: with an affine transform at
    theta = 0 the model *is* the standard logistic, rescaled by the pre-map's
    Jacobian log(2*BOUND / (xmax - xmin)).
    """
    df = pd.DataFrame({"x": np.linspace(-4.0, 6.0, 400)})
    flow = CausalFlowDAG({"x": ContinuousNode(I(transform="Affine"))}, seed=0)
    flow._calibrate(df)
    with torch.no_grad():
        flow.nodes["x"].intercept.theta.zero_()
    xmin, xmax = (
        float(v)
        for v in (flow.nodes["x"].likelihood.xmin, flow.nodes["x"].likelihood.xmax)
    )
    z = (df["x"].to_numpy() - xmin) / (xmax - xmin) * 2 * BOUND - BOUND
    expected = logistic_log_prob(torch.tensor(z, dtype=torch.float32))
    expected = expected + np.log(2 * BOUND / (xmax - xmin))
    np.testing.assert_allclose(flow.log_prob(df), expected.numpy(), atol=1e-5)
    q = df["x"].quantile([0.05, 0.95])
    assert (xmin, xmax) == pytest.approx((q.iloc[0], q.iloc[1]))


def test_range_q_option_sets_the_domain():
    """``range_q`` is an intercept option: 0.0 calibrates the domain to the
    train min/max (the reference comparisons' ``scale_df``), and the value
    survives a save/load round-trip through the spec.
    """
    df = pd.DataFrame({"x": np.linspace(-4.0, 6.0, 400)})
    flow = CausalFlowDAG(
        {"x": ContinuousNode(I(transform_kwargs={"range_q": 0.0}))}, seed=0
    )
    flow._calibrate(df)
    ut = flow.nodes["x"].likelihood
    assert (float(ut.xmin), float(ut.xmax)) == pytest.approx((-4.0, 6.0))
    d = spec_from_dict(spec_to_dict(flow.spec))
    assert d["x"].terms[0] == flow.spec["x"].terms[0]
    with pytest.raises(ValueError, match="range_q"):
        CausalFlowDAG({"x": ContinuousNode(I(transform_kwargs={"range_q": 0.6}))})


def test_shift_curve_matches_the_manual_composition(ls_chain):
    """``shift_curve`` equals the manual composition of the shifts,
    and refuses an unknown shift key with the available ones named.
    """
    from tramdag import CS, ContinuousNode

    df = ls_chain["draw"](400, 0)[["x1", "x2"]]
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(CS("x1"))}
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=5, batch_size=200, seed=0)
    grid = np.linspace(-2, 2, 41)
    x = torch.as_tensor(grid, dtype=torch.float32).view(-1, 1)
    nd = flow.nodes["x2"]
    with torch.no_grad():
        cs = nd.shifts["x1"]
        manual = cs({"x1": x}).numpy().ravel()
    assert np.allclose(flow.shift_curve("x2", "x1", grid), manual)
    with pytest.raises(KeyError, match="available"):
        flow.shift_curve("x2", "nope", grid)


def test_shift_curve_names_a_term_with_several_parents():
    """A joint CS reads several parents, so a 1-D grid is not its input; the
    call names the term and what it reads.
    """
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(),
        "x3": ContinuousNode(CS("x1", "x2")),
    }
    flow = CausalFlowDAG(spec, seed=0)
    with pytest.raises(ValueError, match=r"term 'x1\+x2' reads \('x1', 'x2'\)"):
        flow.shift_curve("x3", "x1+x2", np.linspace(-1, 1, 5))


def test_shift_curve_names_an_ordinal_parent_instead_of_dying_in_torch(ls_chain):
    """An ordinal parent enters one-hot, so a 1-D grid is not its input.

    The call names the ordinal parent instead of failing inside the layer
    with torch's shape message.
    """
    from tramdag import LS, ContinuousNode, OrdinalNode

    df = ls_chain["draw"](200, 0)[["x1", "x2", "t"]]
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(LS("x1")),
        "t": OrdinalNode(2, LS("x1")),
        "y": ContinuousNode(LS("t")),
    }
    df = df.assign(y=df["x2"] - 0.8 * df["t"])
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=2, batch_size=100, seed=0)
    with pytest.raises(TypeError, match="ordinal parent"):
        flow.shift_curve("y", "t", np.linspace(0, 1, 5))


def test_sample_runs_in_float64_with_an_ordinal_parent():
    """An ordinal draw takes the model's dtype, so a float64 flow can sample."""
    spec = {"a": OrdinalNode(2), "b": ContinuousNode(LS("a"))}
    flow = CausalFlowDAG(spec, seed=0).double()
    out = flow.sample(20, seed=0)
    assert out.shape == (20, 2)


def test_a_counterfactual_keeps_the_rows_of_its_latents():
    """sample(u=abduct(df)) keeps df's index, so cf - factual lines up."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=50)}, index=range(100, 150))
    df["y"] = df["x"] + rng.logistic(size=50)
    spec = {"x": ContinuousNode(), "y": ContinuousNode(LS("x"))}
    flow = CausalFlowDAG(spec, seed=0).fit(df, epochs=2, seed=0)
    cf = flow.sample(u=flow.abduct(df), do={"x": 0.0})
    assert list(cf.index) == list(df.index)


def test_a_reversed_frame_gives_the_same_nll():
    """A reversed frame is a negative-stride view; its nll equals the forward one."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=60)})
    df["y"] = df["x"] + rng.logistic(size=60)
    spec = {"x": ContinuousNode(), "y": ContinuousNode(LS("x"))}
    flow = CausalFlowDAG(spec, seed=0).fit(df, epochs=1, seed=0)
    forward = flow.nll(df)
    reverse = flow.nll(df.iloc[::-1])
    assert reverse == pytest.approx(forward, rel=1e-5)


def test_outcome_is_the_single_sink():
    """``outcome()`` names the one childless node and refuses several."""
    chain = {
        "a": ContinuousNode(),
        "b": ContinuousNode(LS("a")),
        "c": OrdinalNode(3, [LS("b")]),
    }
    assert CausalFlowDAG(chain).outcome() == "c"
    fork = {**chain, "d": ContinuousNode(LS("a"))}
    with pytest.raises(ValueError, match=r"\['c', 'd'\]"):
        CausalFlowDAG(fork).outcome()


@pytest.mark.parametrize("init", ["torch", "glorot"])
def test_zero_shift_networks_zeroes_only_the_cs_output_layers(init):
    """Every CS shift starts at 0; every other weight is the seed's."""
    spec = {
        "x0": ContinuousNode(),
        "x1": ContinuousNode(),
        "x2": ContinuousNode(I("x0") + CS("x1")),
        "y": OrdinalNode(3, LS("x0") + CS("x1", "x2")),
    }
    base = CausalFlowDAG(spec, seed=0, init=init).state_dict()
    zeroed = CausalFlowDAG(spec, seed=0, init=init, zero_shift_networks=True)
    out = {"nodes.x2.shifts.x1.net.6.weight", "nodes.y.shifts.x1+x2.net.6.weight"}
    for k, v in zeroed.state_dict().items():
        assert torch.equal(v, torch.zeros_like(v) if k in out else base[k]), k
    df = pd.DataFrame({"x0": [-1.0, 0.5, 2.0], "x1": [0.3, -2.0, 1.0]})
    x2 = zeroed.nodes["x2"]
    values = x2.tensorize(df, ["x0", "x1"])
    _, shift = x2.theta_shift(values, zeroed._encode_transform(values, ["x0", "x1"]), 3)
    assert torch.equal(shift, torch.zeros(3))


def test_init_keeps_the_layers_inside_a_user_network():
    """``init=`` re-draws the layers tramdag builds (an ``MLP``, the LS weight)
    and keeps a user network's own layers, so pretrained weights survive.
    """
    spec = {
        "a": ContinuousNode(),
        "b": ContinuousNode(),
        "y": ContinuousNode(LS("b") + CS("a", net=_Pretrained)),
    }
    torch_init = CausalFlowDAG(spec, seed=0).state_dict()
    normal = CausalFlowDAG(spec, seed=0, init="normal").state_dict()
    kept = "nodes.y.shifts.a.net.body.0.weight"
    for k in (kept, "nodes.y.shifts.a.net.head.0.weight", "nodes.y.shifts.b.fc.weight"):
        assert torch.equal(torch_init[k], normal[k]) == (k == kept), k


@pytest.mark.parametrize("init", ["torch", "glorot", "normal"])
def test_node_start_ignores_other_nodes(init):
    base = {"a": ContinuousNode(), "y": ContinuousNode(LS("a"))}
    other = {
        "a": ContinuousNode(),
        "b": ContinuousNode(CS("a")),
        "y": ContinuousNode(LS("a")),
    }
    s1 = CausalFlowDAG(base, seed=3, init=init).nodes["y"].state_dict()
    s2 = CausalFlowDAG(other, seed=3, init=init).nodes["y"].state_dict()
    s3 = CausalFlowDAG(base, seed=4, init=init).nodes["y"].state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)
    assert not all(torch.equal(s1[k], s3[k]) for k in s1)


def test_seeded_construction_leaves_the_global_stream_alone():
    before = torch.get_rng_state()
    CausalFlowDAG({"x": ContinuousNode(), "y": ContinuousNode(CS("x"))}, seed=5)
    assert torch.equal(torch.get_rng_state(), before)


def test_a_seeded_node_starts_as_in_its_seeded_flow():
    spec = {
        "x": ContinuousNode(),
        "t": OrdinalNode(2, LS("x")),
        "z": ContinuousNode(),
        "y": OrdinalNode(3, CI("x") + CS("z") + VC("x", t="t")),
    }
    flow = CausalFlowDAG(spec, seed=5)
    node = Node("y", spec["y"], flow._build_schema("y"), seed=5)
    want = flow.nodes["y"].state_dict()
    assert all(torch.equal(v, want[k]) for k, v in node.state_dict().items())


def test_hasattr_outcome_does_not_raise_on_two_sinks():
    """``outcome`` is a method, so ``hasattr`` and ``getmembers`` do not raise."""
    spec = {
        "a": ContinuousNode(),
        "b": ContinuousNode(LS("a")),
        "c": ContinuousNode(LS("a")),
    }
    flow = CausalFlowDAG(spec)
    assert hasattr(flow, "outcome")
    assert "outcome" in dict(inspect.getmembers(flow))


# %% private classes -------------------------------------------------------------------
class _Pretrained(nn.Module):
    """A user network: its own ``nn.Sequential`` body and a tramdag ``MLP`` head."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, 3))
        self.head = MLP(3, n_out, (), "ReLU", False)

    def forward(self, x):
        return self.head(self.body(x))
