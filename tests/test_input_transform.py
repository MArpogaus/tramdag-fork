"""``input_transform=`` on a network term: how one network reads its inputs.

Only the networks (complex intercept, complex shift, VC modifiers) take a
transform, over their whole tabular input; a linear shift and a VC treatment
stay raw, so their weights keep their units. Named scales freeze their
statistics column by column from the network's training input at
calibration, never from the batch.
"""

# %% imports ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import pytest
import torch

from tramdag import CI, CS, LS, VC, CausalFlowDAG, ContinuousNode, Node, OrdinalNode
from tramdag.spec import encode, spec_from_dict, spec_to_dict
from tramdag.transforms import InputTransform, MinMax, Standardize

# %% global variables ------------------------------------------------------------------
SPEC = {
    "x1": ContinuousNode(),
    "x2": ContinuousNode(CI("x1", units=[4], input_transform="MinMax")),
    "x3": ContinuousNode(CS("x1", units=[4], input_transform="MinMax") + LS("x2")),
}


# %% private functions -----------------------------------------------------------------
def _tensors(df):
    return {c: torch.tensor(df[c].to_numpy(), dtype=torch.float32) for c in df}


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(5.0, 3.0, n)
    x2 = 0.5 * x1 + rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x2 - x1 + rng.normal(size=n)})


def _age_frame(scale, n=300, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.normal(70.0, 13.0, n) if scale else rng.normal(0.0, 1.0, n)
    return pd.DataFrame({"age": age, "y": 0.02 * age + rng.normal(size=n)})


def _unscaled_flow():
    spec = {
        "age": ContinuousNode(),
        "y": ContinuousNode(CS("age", units=[4])),
    }
    return CausalFlowDAG(spec, seed=0), _age_frame(True)


def _warned_from(call):
    with pytest.warns(UserWarning, match="Standardize") as rec:
        call()
    assert len(rec) == 1
    return rec[0].filename


# %% private classes -------------------------------------------------------------------
class _Halve(InputTransform):
    def forward(self, x):
        return x / 2.0


class _Center(InputTransform):
    def __init__(self, width):
        super().__init__(width)
        self.register_buffer("mean", torch.zeros(width))

    def calibrate(self, column):
        self.mean.copy_(column.mean(0))

    def forward(self, x):
        return x - self.mean


class _MixedScale(InputTransform):
    """MinMax on the first and the last column, Standardize on the middle one."""

    def __init__(self, width):
        super().__init__(width)
        self.outer = MinMax(2)
        self.middle = Standardize(1)

    def calibrate(self, x):
        self.outer.calibrate(x[:, [0, 2]])
        self.middle.calibrate(x[:, [1]])

    def forward(self, x):
        outer = self.outer(x[:, [0, 2]])
        return torch.cat([outer[:, :1], self.middle(x[:, [1]]), outer[:, 1:]], dim=1)


class _RawFirst(InputTransform):
    """Keep the first column raw and MinMax the second."""

    def __init__(self, width):
        super().__init__(width)
        self.second = MinMax(1)

    def calibrate(self, x):
        self.second.calibrate(x[:, 1:])

    def forward(self, x):
        return torch.cat([x[:, :1], self.second(x[:, 1:])], dim=1)


# %% public functions ------------------------------------------------------------------
def test_an_unknown_input_transform_name_raises():
    with pytest.raises(AttributeError, match="has no attribute 'zscale'"):
        CS("x", input_transform="zscale")


def test_an_ordinal_node_takes_no_input_transform():
    with pytest.raises(TypeError, match="input_transform"):
        OrdinalNode(2, input_transform="MinMax")


def test_net_inputs_span_unit_interval_after_first_fit():
    df = _frame()
    flow = CausalFlowDAG(SPEC, seed=0)
    flow.fit(df, epochs=1, batch_size=100, seed=0)
    feats = encode(flow.spec, _tensors(df))
    for module in (flow.nodes["x2"].intercept, flow.nodes["x3"].shifts["x1"]):
        scaled = module.net_input(feats, len(df))[0]
        assert torch.allclose(scaled.min(0).values, torch.zeros(scaled.shape[1]))
        assert torch.allclose(scaled.max(0).values, torch.ones(scaled.shape[1]))
    flow.fit(df + 10.0, epochs=1, batch_size=100, seed=0)
    lo = float(flow.nodes["x2"].intercept.net_input.input_transform.lo[0])
    assert lo == pytest.approx(df["x1"].min())


def test_standardize_freezes_train_mean_and_std():
    df = _frame()
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CI("x1", units=[4], input_transform="Standardize")),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df[["x1", "x2"]], epochs=1, batch_size=100, seed=0)
    x = torch.tensor(df["x1"].to_numpy(), dtype=torch.float32)
    z = flow.nodes["x2"].intercept.net_input({"x1": x.view(-1, 1)}, len(x))[0]
    expected = (x - x.mean()) / x.std(correction=1)
    assert torch.allclose(z.ravel(), expected, atol=1e-5)


@pytest.mark.parametrize("scale", ["Standardize", "MinMax"])
def test_a_float64_flow_freezes_float64_statistics(scale):
    df = _frame()
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CI("x1", units=[4], input_transform=scale)),
    }
    flow = CausalFlowDAG(spec, seed=0).double()
    flow._calibrate(df)
    x1 = df["x1"].to_numpy()
    tr = flow.nodes["x2"].intercept.net_input.input_transform
    if scale == "Standardize":
        np.testing.assert_allclose(tr.mean.item(), x1.mean(), rtol=1e-14, atol=0)
        np.testing.assert_allclose(tr.std.item(), x1.std(ddof=1), rtol=1e-14, atol=0)
    else:
        assert tr.lo.dtype == torch.float64
        assert (tr.lo.item(), tr.hi.item()) == (x1.min(), x1.max())


def test_each_column_freezes_its_own_statistics():
    df = _frame()
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(),
        "x3": ContinuousNode(CS("x2", "x1", units=[4], input_transform="Standardize")),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow._calibrate(df)
    means = flow.nodes["x3"].shifts["x2+x1"].net_input.input_transform.mean.tolist()
    np.testing.assert_allclose(means, df[["x2", "x1"]].mean(), rtol=1e-6)


def test_a_custom_transform_calibrates_on_the_encoded_training_column():
    df = _frame()
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CI("x1", units=[4], input_transform=_Center)),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df[["x1", "x2"]], epochs=1, batch_size=100, seed=0)
    batch = torch.tensor([1.0, 2.0, 3.0])
    got = flow.nodes["x2"].intercept.net_input({"x1": batch.view(-1, 1)}, 3)[0]
    mean = float(torch.tensor(df["x1"].to_numpy(), dtype=torch.float32).mean())
    assert torch.allclose(got, batch.view(-1, 1) - mean, atol=1e-6)


def test_save_rejects_a_local_class_and_accepts_a_module_class(tmp_path):
    class Local(InputTransform):
        def forward(self, x):
            return x

    df = _frame()
    lam = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CI("x1", units=[4], input_transform=Local)),
    }
    flow = CausalFlowDAG(lam, seed=0)
    flow.fit(df[["x1", "x2"]], epochs=1, batch_size=100, seed=0)
    with pytest.raises(ValueError, match="picklable"):
        flow.save(tmp_path / "no.pt")

    ok = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CI("x1", units=[4], input_transform=_Halve)),
    }
    flow = CausalFlowDAG(ok, seed=0)
    flow.fit(df[["x1", "x2"]], epochs=1, batch_size=100, seed=0)
    flow.save(tmp_path / "ok.pt")
    loaded = CausalFlowDAG.load(tmp_path / "ok.pt")
    u = pd.DataFrame(
        np.random.default_rng(1).logistic(size=(20, 2)), columns=["x1", "x2"]
    )
    pd.testing.assert_frame_equal(
        flow.sample(20, u=u, do={"x1": 9.0}), loaded.sample(20, u=u, do={"x1": 9.0})
    )


def test_save_load_keeps_option_and_calibration(tmp_path):
    df = _frame()
    flow = CausalFlowDAG(SPEC, seed=0)
    flow.fit(df, epochs=1, batch_size=100, seed=0)
    flow.save(tmp_path / "flow.pt")
    loaded = CausalFlowDAG.load(tmp_path / "flow.pt")
    assert isinstance(loaded.nodes["x2"].intercept.net_input.input_transform, MinMax)
    assert loaded.spec["x2"].terms[0].input_transform is MinMax
    u = pd.DataFrame(np.random.default_rng(1).logistic(size=(20, 3)), columns=SPEC)
    pd.testing.assert_frame_equal(
        flow.sample(20, u=u, do={"x1": 9.0}), loaded.sample(20, u=u, do={"x1": 9.0})
    )


def test_mixed_node_scales_only_its_network():
    """``CS("x1") + LS("x2")`` with ``x1`` scaled: net scaled, LS raw."""
    df = _frame()
    flow = CausalFlowDAG(SPEC, seed=0)
    flow.fit(df, epochs=1, batch_size=100, seed=0)
    nd = flow.nodes["x3"]
    values = _tensors(df)
    grid = df["x1"].to_numpy()
    with torch.no_grad():
        _, shift = nd(nd.inputs(values), len(df))
    cs = flow.shift_curve("x3", "x1", grid)
    ls = float(flow.ls_coefficients()["x3"]["x2"][0]) * df["x2"].to_numpy()
    np.testing.assert_allclose(shift.numpy(), cs + ls, atol=1e-5)


def test_one_parent_reads_raw_in_ls_and_scaled_in_a_vc_head():
    """``LS("x") + VC("x", t="t")``: the LS weight multiplies the raw ``x``,
    the VC head reads ``x`` through the scale of its term.
    """
    rng = np.random.default_rng(3)
    n = 200
    x = rng.normal(50.0, 10.0, n)
    t = rng.integers(0, 2, n)
    df = pd.DataFrame({"x": x, "t": t, "y": 0.1 * x + t + rng.normal(size=n)})
    spec = {
        "x": ContinuousNode(),
        "t": OrdinalNode(2),
        "y": ContinuousNode(
            LS("x") + VC("x", t="t", units=[4], input_transform="MinMax")
        ),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=1, batch_size=100, seed=0)
    nd = flow.nodes["y"]
    values = _tensors(df)
    with torch.no_grad():
        _, shift = nd(nd.inputs(values), n)
    w = float(flow.ls_coefficients()["y"]["x"][0])
    beta = flow.varying_coefficients(df, "y")
    xs = (x - x.min()) / (x.max() - x.min())
    vc = nd.shifts["t"]
    with torch.no_grad():
        net = vc.net(torch.tensor(xs, dtype=torch.float32)[:, None]).squeeze(-1)
        head = vc.beta0 + net - vc.center
    np.testing.assert_allclose(beta, head.numpy(), atol=1e-6)
    np.testing.assert_allclose(shift.numpy(), w * x + beta * t, rtol=1e-5, atol=1e-4)


def test_read_outs_use_the_scaled_inputs():
    """``varying_coefficients`` and ``intercept_contributions`` see the fitted model."""
    rng = np.random.default_rng(2)
    n = 300
    x1, x2 = rng.normal(5, 3, n), rng.normal(-4, 2, n)
    t = rng.integers(0, 2, n)
    df = pd.DataFrame(
        {"x1": x1, "x2": x2, "t": t, "y": x1 - x2 + t * x1 + rng.normal(size=n)}
    )
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(),
        "t": OrdinalNode(2, LS("x1")),
        "y": ContinuousNode(
            CI("x1", "x2", units=[4], allow_interaction=False, input_transform="MinMax")
            + VC("x1", t="t", units=[4], input_transform="MinMax")
        ),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=1, batch_size=100, seed=0)
    nd = flow.nodes["y"]
    feats = encode(flow.spec, _tensors(df))
    with torch.no_grad():
        vc = nd.shifts["t"]
        beta = vc.beta(feats, len(df))
        parts = flow.intercept_contributions(df, "y")
        raw = nd.intercept.nets[0](*nd.intercept.net_inputs[0](feats, len(df)))
    np.testing.assert_allclose(flow.varying_coefficients(df, "y"), beta.numpy().ravel())
    np.testing.assert_allclose(
        parts["contributions"]["x1"], (raw - raw.mean(0)).numpy(), atol=1e-6
    )


def test_ordinal_parent_passes_through_one_hot():
    spec = {
        "k": OrdinalNode(3),
        "y": ContinuousNode(CS("k", units=[4])),
    }
    df = pd.DataFrame({"k": [0, 1, 2, 1], "y": [0.1, 0.5, -0.3, 0.2]})
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=1, batch_size=4, seed=0)
    values = _tensors(df)
    x = flow.nodes["y"].shifts["k"].net_input(encode(flow.spec, values), len(df))[0]
    assert torch.equal(x, torch.nn.functional.one_hot(values["k"].long(), 3).float())


def test_degenerate_column_is_rejected():
    """A constant column has no transform domain and no statistics: fail loudly.

    Calibration checks the node's own quantiles before it freezes the scale,
    so nothing trains into NaN.
    """
    df = _frame().assign(x1=1.0)
    flow = CausalFlowDAG(SPEC, seed=0)
    with pytest.raises(ValueError, match="quantiles coincide"):
        flow.fit(df, epochs=1, batch_size=100)


@pytest.mark.parametrize(
    "term",
    [
        CI("age", units=[4]),
        CS("age", units=[4]),
        VC("age", t="t", units=[4]),
    ],
)
def test_calibrate_warns_about_a_large_unscaled_parent(term):
    df = _age_frame(True).assign(t=lambda d: (d["age"] > 70).astype(int))
    spec = {"age": ContinuousNode(), "t": OrdinalNode(2), "y": ContinuousNode(term)}
    flow = CausalFlowDAG(spec, seed=0)
    with pytest.warns(UserWarning, match=r"node 'y'.*\['age'\].*Standardize") as rec:
        flow._calibrate(df)
    assert len(rec) == 1


@pytest.mark.parametrize(
    "entry", ["flow.fit", "flow.fit_jointly", "node.fit", "calibrate"]
)
def test_unscaled_warning_points_at_the_user_call(entry):
    flow, df = _unscaled_flow()
    node = flow.nodes["y"]
    calls = {
        "flow.fit": lambda: flow.fit(df, epochs=1, batch_size=100),
        "flow.fit_jointly": lambda: flow.fit_jointly(df, epochs=1, batch_size=100),
        "node.fit": lambda: node.fit(df, epochs=1, batch_size=100),
        "calibrate": lambda: node.calibrate(df),
    }
    assert _warned_from(calls[entry]) == __file__


def test_calibrate_is_silent_with_a_scale_or_a_small_parent(recwarn):
    big = _age_frame(True)
    spec = {
        "age": ContinuousNode(),
        "y": ContinuousNode(CS("age", units=[4], input_transform="Standardize")),
    }
    CausalFlowDAG(spec, seed=0)._calibrate(big)
    spec["y"] = ContinuousNode(CS("age", units=[4]))
    CausalFlowDAG(spec, seed=0)._calibrate(_age_frame(False))
    spec["y"] = ContinuousNode(LS("age"))
    CausalFlowDAG(spec, seed=0)._calibrate(big)
    assert not [w for w in recwarn if "input_transform" in str(w.message)]


def test_a_custom_transform_scales_each_column_of_a_joint_network_its_own_way():
    """One transform over the joint input of a network can scale each column
    its own way; a column it leaves alone stays raw.
    """
    df = _frame()
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(),
        "x3": ContinuousNode(),
        "y": ContinuousNode(
            CS("x1", "x2", "x3", units=[4], input_transform=_MixedScale)
        ),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow._calibrate(df.assign(y=0.0 + df["x1"]))
    scale = flow.nodes["y"].shifts["x1+x2+x3"].net_input.input_transform
    cols = torch.tensor(df[["x1", "x3"]].to_numpy(), dtype=torch.float32)
    lo, hi = scale.outer.lo, scale.outer.hi
    assert torch.equal(lo, cols.min(0).values)
    assert torch.equal(hi, cols.max(0).values)
    x2 = torch.tensor(df[["x2"]].to_numpy(), dtype=torch.float32)
    assert torch.equal(scale.middle.mean, x2.mean(0))

    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(),
        "y": ContinuousNode(CS("x1", "x2", input_transform=_RawFirst)),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow._calibrate(df.assign(y=0.0 + df["x1"]))
    values = _tensors(df)
    x = flow.nodes["y"].shifts["x1+x2"].net_input(encode(flow.spec, values), len(df))[0]
    assert torch.equal(x[:, 0], values["x1"])
    assert not torch.equal(x[:, 1], values["x2"])


def test_an_ordinal_parent_keeps_the_scaling_warning_of_a_continuous_one():
    df = _age_frame(True).assign(s=lambda d: (d["age"] > 70).astype(int))
    spec = {
        "age": ContinuousNode(),
        "s": OrdinalNode(2),
        "y": ContinuousNode(CS("age", "s")),
    }
    flow = CausalFlowDAG(spec, seed=0)
    with pytest.warns(UserWarning, match=r"\['age'\]"):
        flow._calibrate(df)


def test_a_lone_node_saves_and_loads_the_scale_of_its_network(tmp_path):
    df = _frame()
    flow = CausalFlowDAG(SPEC, seed=0)
    flow.fit(df, epochs=1, batch_size=100, seed=0)
    flow.nodes["x2"].save(tmp_path / "x2.pt")
    loaded = Node.load(tmp_path / "x2.pt")
    want = flow.nodes["x2"].intercept.net_input.input_transform
    got = loaded.intercept.net_input.input_transform
    assert (float(got.lo[0]), float(got.hi[0])) == (
        float(want.lo[0]),
        float(want.hi[0]),
    )
    assert loaded.nll(df) == pytest.approx(flow.nodes["x2"].nll(df), rel=1e-6)


def test_a_lone_node_freezes_the_scale_of_its_own_network():
    df = _frame()
    flow = CausalFlowDAG(SPEC, seed=0)
    flow.nodes["x2"].fit(df, epochs=1, batch_size=100)
    lo = float(flow.nodes["x2"].intercept.net_input.input_transform.lo[0])
    assert lo == pytest.approx(df["x1"].min())
    assert not bool(flow.nodes["x1"].calibrated)


def test_the_wire_form_carries_the_scale_and_strict_loading_needs_it():
    wire = spec_to_dict(SPEC)
    ci = wire["x2"]["terms"][0]["options"]
    assert ci["input_transform"] == "tramdag.transforms.MinMax"
    assert "input_transform" not in wire["x1"]["terms"][0]["options"]
    assert "input_transform" not in wire["x3"]["terms"][2]["options"]
    assert spec_from_dict(wire, strict=True) == SPEC
    del ci["input_transform"]
    assert spec_from_dict(wire)["x2"].terms[0].input_transform is None
    with pytest.raises(
        ValueError, match=r"node 'x2': .* omits option 'input_transform'"
    ):
        spec_from_dict(wire, strict=True)


def test_a_parent_that_only_an_ls_reads_needs_no_frozen_scale(tmp_path):
    """The guards of calibration and save look at the network parents only."""
    df = _frame()
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(LS("x1")),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.nodes["x2"].fit(df[["x1", "x2"]], epochs=1, batch_size=100, seed=0)
    flow.nodes["x2"].save(tmp_path / "x2.pt")


def test_a_module_level_input_transform_writes_its_import_path():
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CS("x1", units=(4,), input_transform=_Halve)),
    }
    wire = spec_to_dict(spec)
    assert wire["x2"]["terms"][1]["options"]["input_transform"] == (
        "test_input_transform._Halve"
    )
    assert spec_from_dict(wire, strict=True) == spec


@pytest.mark.parametrize("scale", ["MinMax", "Standardize"])
def test_a_constant_network_column_refuses_a_scale(scale):
    """A constant column gives a scale no spread; calibration says what to do."""
    df = _frame().assign(x1=2.0)
    node = Node("x2", ContinuousNode(CS("x1", input_transform=scale)), SPEC)
    with pytest.raises(
        ValueError, match=r"column\(s\) \[0\].*constant.*input_transform"
    ):
        node.calibrate(df)
