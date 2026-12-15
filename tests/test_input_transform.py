"""Per-term ``input_transform=``: the networks' input scaling, one per net.

Only the term's own network (complex intercept, complex shift, VC modifiers)
sees the transformed parents; a linear shift stays raw so its weight keeps
its units. Named strategies freeze their statistics from the training rows at
calibration; a callable ``fn(x, train)`` receives the frozen raw train
column, never the batch's.
"""

# %% imports ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import pytest
import torch

from tramdag import CI, CS, LS, VC, CausalFlowDAG, ContinuousNode, OrdinalNode

# %% global variables ------------------------------------------------------------------
SPEC = {
    "x1": ContinuousNode(),
    "x2": ContinuousNode(CI("x1", units=[4], input_transform="minmax")),
    "x3": ContinuousNode(CS("x1", units=[4], input_transform="minmax") + LS("x2")),
}


# %% private functions -----------------------------------------------------------------
def _tensors(df):
    return {c: torch.tensor(df[c].to_numpy(), dtype=torch.float32) for c in df}


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(5.0, 3.0, n)
    x2 = 0.5 * x1 + rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x2 - x1 + rng.normal(size=n)})


def _halve(x, train):
    return x / 2.0


# %% public functions ------------------------------------------------------------------
def test_invalid_value_rejected():
    with pytest.raises(ValueError, match="input_transform"):
        CausalFlowDAG(
            {
                "a": ContinuousNode(),
                "b": ContinuousNode(CI("a", input_transform="zscale")),
            }
        )


def test_simple_intercept_rejects_the_option():
    from tramdag import SI

    with pytest.raises(TypeError, match=r"no network.*input_transform='"):
        CausalFlowDAG({"a": ContinuousNode(SI(input_transform="minmax"))})


def test_net_inputs_span_unit_interval_after_first_fit():
    df = _frame()
    flow = CausalFlowDAG(SPEC, seed=0)
    flow.fit(df, epochs=1, batch_size=100, seed=0)
    feats = flow._represent(_tensors(df), list(df))
    for module in (flow.nodes["x2"].intercept, flow.nodes["x3"].shifts["x1"]):
        scaled, _ = module._gather_inputs(feats, ("x1",))
        assert torch.allclose(scaled.min(0).values, torch.zeros(scaled.shape[1]))
        assert torch.allclose(scaled.max(0).values, torch.ones(scaled.shape[1]))
    flow.fit(df + 10.0, epochs=1, batch_size=100, seed=0)
    lo = float(flow.nodes["x2"].intercept.input_transform.lo[0])
    assert lo == pytest.approx(df["x1"].min())


def test_standardize_freezes_train_mean_and_std():
    df = _frame()
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CI("x1", units=[4], input_transform="standardize")),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df[["x1", "x2"]], epochs=1, batch_size=100, seed=0)
    feats = flow._represent(_tensors(df[["x1", "x2"]]), ["x1", "x2"])
    z, _ = flow.nodes["x2"].intercept._gather_inputs(feats, ("x1",))
    x = torch.tensor(df["x1"].to_numpy(), dtype=torch.float32)
    expected = (x - x.mean()) / x.std(correction=1)
    assert torch.allclose(z.ravel(), expected, atol=1e-5)


def test_a_float64_flow_freezes_float64_statistics():
    df = _frame()
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CI("x1", units=[4], input_transform="standardize")),
        "x3": ContinuousNode(CS("x1", units=[4], input_transform=_halve)),
    }
    flow = CausalFlowDAG(spec, seed=0).double()
    flow._calibrate(df)
    x1 = df["x1"].to_numpy()
    tr = flow.nodes["x2"].intercept.input_transform
    np.testing.assert_allclose(tr.mean.item(), x1.mean(), rtol=1e-14, atol=0)
    np.testing.assert_allclose(tr.std.item(), x1.std(ddof=1), rtol=1e-14, atol=0)
    train = flow.nodes["x3"].shifts["x1"].input_transform.train_cols
    assert train.dtype == torch.float64
    np.testing.assert_array_equal(train.numpy().ravel(), x1)


def test_transformed_parents_may_run_against_the_frame_order():
    df = _frame()
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(),
        "x3": ContinuousNode(CS("x2", "x1", units=[4], input_transform="standardize")),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow._calibrate(df)
    tr = flow.nodes["x3"].shifts["x2+x1"].input_transform
    np.testing.assert_allclose(tr.mean.numpy(), df[["x2", "x1"]].mean(), rtol=1e-6)


def test_load_gives_the_frozen_train_column_the_model_dtype(tmp_path):
    df = _frame()
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CS("x1", units=[4], input_transform=_halve)),
    }
    flow = CausalFlowDAG(spec, seed=0).double()
    flow._calibrate(df)
    flow.save(tmp_path / "f.pt")
    back = CausalFlowDAG.load(tmp_path / "f.pt")
    train = back.nodes["x2"].shifts["x1"].input_transform.train_cols
    assert train.dtype == torch.float32


def test_callable_gets_the_frozen_train_column():
    df = _frame()
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(
            CI(
                "x1",
                units=[4],
                input_transform=lambda x, train: x / train.std(),
            )
        ),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df[["x1", "x2"]], epochs=1, batch_size=100, seed=0)
    nd = flow.nodes["x2"]
    batch = {"x1": torch.tensor([[1.0], [2.0], [3.0]])}
    got, _ = nd.intercept._gather_inputs(batch, ("x1",))
    train_std = float(torch.tensor(df["x1"].to_numpy(), dtype=torch.float32).std())
    assert torch.allclose(got, batch["x1"] / train_std, atol=1e-6)


def test_save_rejects_a_lambda_and_accepts_a_module_function(tmp_path):
    df = _frame()
    lam = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CI("x1", units=[4], input_transform=lambda x, t: x)),
    }
    flow = CausalFlowDAG(lam, seed=0)
    flow.fit(df[["x1", "x2"]], epochs=1, batch_size=100, seed=0)
    with pytest.raises(ValueError, match="picklable"):
        flow.save(tmp_path / "no.pt")

    ok = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CI("x1", units=[4], input_transform=_halve)),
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
    assert loaded.nodes["x2"].intercept.input_transform.methods["x1"] == "minmax"
    u = pd.DataFrame(np.random.default_rng(1).logistic(size=(20, 3)), columns=SPEC)
    pd.testing.assert_frame_equal(
        flow.sample(20, u=u, do={"x1": 9.0}), loaded.sample(20, u=u, do={"x1": 9.0})
    )


def test_mixed_node_transforms_only_its_own_term():
    """``CS("x1", input_transform=...) + LS("x2")``: net scaled, LS raw."""
    df = _frame()
    flow = CausalFlowDAG(SPEC, seed=0)
    flow.fit(df, epochs=1, batch_size=100, seed=0)
    nd = flow.nodes["x3"]
    values = _tensors(df)
    feats = flow._represent(values, list(df))
    grid = df["x1"].to_numpy()
    with torch.no_grad():
        _, shift = nd.theta_shift(values, feats, len(df))
    cs = flow.shift_curve("x3", "x1", grid)
    ls = float(flow.ls_coefficients()["x3"]["x2"][0]) * df["x2"].to_numpy()
    np.testing.assert_allclose(shift.numpy(), cs + ls, atol=1e-5)


def test_read_outs_use_the_transformed_inputs():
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
            CI(
                "x1",
                "x2",
                units=[4],
                allow_interaction=False,
                input_transform="minmax",
            )
            + VC("x1", t="t", units=[4], input_transform="minmax")
        ),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=1, batch_size=100, seed=0)
    nd = flow.nodes["y"]
    feats = flow._represent(_tensors(df), list(df))
    with torch.no_grad():
        vc = nd.shifts["t"]
        beta = vc.beta(vc._gather_inputs(feats, ("x1",))[0], len(df))
        parts = flow.intercept_contributions(df, "y")
        raw = nd.intercept.nets[0](nd.intercept._gather_inputs(feats, ("x1",))[0])
    np.testing.assert_allclose(flow.varying_coefficients(df, "y"), beta.numpy().ravel())
    np.testing.assert_allclose(
        parts["contributions"]["x1"], (raw - raw.mean(0)).numpy(), atol=1e-6
    )


def test_ordinal_parent_passes_through_one_hot():
    spec = {
        "k": OrdinalNode(3),
        "y": ContinuousNode(CS("k", units=[4], input_transform="minmax")),
    }
    df = pd.DataFrame({"k": [0, 1, 2, 1], "y": [0.1, 0.5, -0.3, 0.2]})
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=1, batch_size=4, seed=0)
    feats = flow._represent(_tensors(df), list(df))
    x, _ = flow.nodes["y"].shifts["k"]._gather_inputs(feats, ("k",))
    assert torch.equal(x, feats["k"])


def test_degenerate_column_is_rejected():
    """A constant column has no transform domain and no statistics: fail loudly.

    Calibration checks the node's own quantiles first, so that message wins
    over the input-transform one; either way nothing trains into NaN.
    """
    df = _frame().assign(x1=1.0)
    flow = CausalFlowDAG(SPEC, seed=0)
    with pytest.raises(ValueError, match="quantiles coincide"):
        flow.fit(df, epochs=1, batch_size=100)


def _age_frame(scale, n=300, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.normal(70.0, 13.0, n) if scale else rng.normal(0.0, 1.0, n)
    return pd.DataFrame({"age": age, "y": 0.02 * age + rng.normal(size=n)})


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
    with pytest.warns(UserWarning, match=r"node 'y'.*\['age'\].*standardize") as rec:
        flow._calibrate(df)
    assert len(rec) == 1


def _unscaled_flow():
    spec = {
        "age": ContinuousNode(),
        "y": ContinuousNode(CS("age", units=[4])),
    }
    return CausalFlowDAG(spec, seed=0), _age_frame(True)


def _warned_from(call):
    with pytest.warns(UserWarning, match="standardize") as rec:
        call()
    assert len(rec) == 1
    return rec[0].filename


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


def test_calibrate_is_silent_with_a_transform_or_a_small_parent(recwarn):
    big = _age_frame(True)
    spec = {
        "age": ContinuousNode(),
        "y": ContinuousNode(CS("age", units=[4], input_transform="standardize")),
    }
    CausalFlowDAG(spec, seed=0)._calibrate(big)
    spec["y"] = ContinuousNode(CS("age", units=[4]))
    CausalFlowDAG(spec, seed=0)._calibrate(_age_frame(False))
    spec["y"] = ContinuousNode(LS("age"))
    CausalFlowDAG(spec, seed=0)._calibrate(big)
    assert not [w for w in recwarn if "input_transform" in str(w.message)]


def test_a_mapping_gives_each_input_its_own_transform():
    """Each kind freezes its statistics in the term's column order, whatever
    the order of the mapping; an input the mapping skips stays raw.
    """
    df = _frame()
    term = CS(
        "x1",
        "x2",
        "x3",
        units=[4],
        input_transform={"x3": "minmax", "x2": "standardize", "x1": "minmax"},
    )
    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(),
        "x3": ContinuousNode(),
        "y": ContinuousNode(term),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow._calibrate(df.assign(y=0.0 + df["x1"]))
    tr = flow.nodes["y"].shifts["x1+x2+x3"].input_transform
    cols = torch.tensor(df[["x1", "x3"]].to_numpy(), dtype=torch.float32)
    assert torch.equal(tr.lo, cols.min(0).values)
    assert torch.equal(tr.hi, cols.max(0).values)
    x2 = torch.tensor(df[["x2"]].to_numpy(), dtype=torch.float32)
    assert torch.equal(tr.mean, x2.mean(0))
    assert tr.methods == {"x1": "minmax", "x2": "standardize", "x3": "minmax"}

    partial = CS("x1", "x2", input_transform={"x2": "minmax"})
    spec["y"] = ContinuousNode(partial)
    flow = CausalFlowDAG(spec, seed=0)
    flow._calibrate(df.assign(y=0.0 + df["x1"]))
    nd = flow.nodes["y"]
    feats = nd.features(_tensors(df))
    x, _ = nd.shifts["x1+x2"]._gather_inputs(feats, ("x1", "x2"))
    assert torch.equal(x[:, 0], feats["x1"][:, 0])
    assert not torch.equal(x[:, 1], feats["x2"][:, 0])


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (
            lambda: CS("x1", input_transform={"x9": "minmax"}),
            r"CS\(\.\.\.\): input_transform names 'x9'.*it reads \('x1',\)",
        ),
        (
            lambda: VC("x1", t="t", input_transform={"t": "minmax"}),
            r"VC\(\.\.\.\): input_transform names 't'.*it reads \('x1',\)",
        ),
        (
            lambda: CI("x1", input_transform={"x1": "zscale"}),
            r"or a mapping of these, got 'zscale' for 'x1'",
        ),
        (
            lambda: CI("x1", input_transform="zscale"),
            r"or a mapping of these, got 'zscale'$",
        ),
    ],
)
def test_a_mapping_names_inputs_the_network_reads(make, match):
    with pytest.raises(ValueError, match=match):
        make()


def test_a_mapping_ignores_an_ordinal_input_and_warns_for_a_skipped_one():
    """An ordinal key is ignored, as the plain form ignores ordinal parents;
    a continuous parent the mapping skips keeps its scaling warning.
    """
    df = _age_frame(True).assign(s=lambda d: (d["age"] > 70).astype(int))
    term = CS("age", "s", input_transform={"s": "minmax"})
    spec = {"age": ContinuousNode(), "s": OrdinalNode(2), "y": ContinuousNode(term)}
    flow = CausalFlowDAG(spec, seed=0)
    with pytest.warns(UserWarning, match=r"\['age'\]"):
        flow._calibrate(df)
    assert flow.nodes["y"].shifts["age+s"].input_transform is None
