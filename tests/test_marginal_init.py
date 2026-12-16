"""Tests for ``marginal_init`` — the calibrated start of each simple
intercept's transform to the empirical marginal.

What it guarantees:
- Bernstein simple intercepts start at the Bernstein approximation of
  logit(F_hat(y)), the empirical marginal, with the domain ends on the
  standard-logistic 5%/95% quantiles (±2.944) — not zuko's ~2.5×-too-steep
  zero θ. Without a column the start is the plain linear map between those ends.
- Ordinal simple intercepts start with cutpoints reproducing the empirical class
  frequencies.
- It only touches `SimpleInterceptModule` intercepts — parented `I` terms are
  left alone.
- It is a *pure init* for an all-`LS` model: a marginal-init fit and a default fit
  converge to the same optimum.
"""

# %% imports ---------------------------------------------------------------------------
import math

import numpy as np
import pandas as pd
import pytest
import torch

from tramdag import LS, CausalFlowDAG, ContinuousNode, I, OrdinalNode
from tramdag.modules import ComplexInterceptModule, SimpleInterceptModule
from tramdag.transforms import Bernstein, OrdinalCutpoints


# %% private functions -----------------------------------------------------------------
def _mixed_flow_and_df():
    """Flow with a Bernstein root, an ordinal root, and a continuous node whose
    parent enters as `I("x1")`, so its intercept is a ComplexInterceptModule and
    not a root.
    """
    spec = {
        "x1": ContinuousNode(),
        "y": OrdinalNode(levels=4),
        "x2": ContinuousNode(I("x1")),
    }
    torch.manual_seed(0)
    flow = CausalFlowDAG(spec)
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=400),
            "y": rng.integers(0, 4, size=400).astype(float),
            "x2": rng.normal(size=400),
        }
    )
    return flow, df


# %% public functions ------------------------------------------------------------------
def test_bernstein_marginal_init_is_calibrated_logistic_map():
    """marginal_init θ maps the pre-scaled domain onto [logit .05, logit .95]."""
    ut = Bernstein()
    ut.set_range(-5.0, 5.0)
    theta = ut.marginal_init_theta(None)
    x = torch.tensor([-5.0, 0.0, 5.0])
    z0, _ = ut.forward(theta.unsqueeze(0).expand(3, -1), x)
    logit05 = math.log(0.05) - math.log(0.95)
    np.testing.assert_allclose(z0.detach().numpy(), [logit05, 0.0, -logit05], atol=1e-3)


def test_ordinal_marginal_init_reproduces_class_frequencies():
    """Cutpoints from class counts reproduce the empirical class PMF."""
    counts = np.array([50, 30, 15, 5])
    likelihood = OrdinalCutpoints(len(counts))
    column = pd.Series(np.repeat(np.arange(len(counts)), counts))
    tt = likelihood.marginal_init_theta(column)
    pmf = likelihood.pmf(tt.unsqueeze(0), torch.zeros(1))[0].numpy()
    np.testing.assert_allclose(pmf, counts / counts.sum(), atol=1e-4)


def test_marginal_init_only_touches_simple_intercepts():
    flow, df = _mixed_flow_and_df()
    assert isinstance(flow.nodes["x2"].intercept, ComplexInterceptModule)
    assert isinstance(flow.nodes["x1"].intercept, SimpleInterceptModule)

    root_x1_before = flow.nodes["x1"].intercept.theta.detach().clone()
    root_y_before = flow.nodes["y"].intercept.theta.detach().clone()
    ci_before = {
        k: v.detach().clone()
        for k, v in flow.nodes["x2"].intercept.state_dict().items()
    }

    assert flow._calibrate(df, marginal_init=True) is flow

    assert not torch.allclose(flow.nodes["x1"].intercept.theta.detach(), root_x1_before)
    assert not torch.allclose(flow.nodes["y"].intercept.theta.detach(), root_y_before)
    np.testing.assert_allclose(
        flow.nodes["x1"].intercept.theta.detach().numpy(),
        flow.nodes["x1"].likelihood.marginal_init_theta(df["x1"].to_numpy()).numpy(),
        atol=1e-6,
    )
    for k, v in flow.nodes["x2"].intercept.state_dict().items():
        assert torch.equal(v.detach(), ci_before[k]), f"ci param {k} changed"


def test_calibrate_leaves_the_weights_alone_unless_asked():
    flow, df = _mixed_flow_and_df()
    flow._calibrate(df)
    assert torch.allclose(
        flow.nodes["x1"].intercept.theta.detach(),
        torch.zeros_like(flow.nodes["x1"].intercept.theta),
    )


def test_calibrate_sets_the_marginal_start_when_asked():
    flow, df = _mixed_flow_and_df()
    flow._calibrate(df, marginal_init=True)
    np.testing.assert_allclose(
        flow.nodes["x1"].intercept.theta.detach().numpy(),
        flow.nodes["x1"].likelihood.marginal_init_theta(df["x1"].to_numpy()).numpy(),
        atol=1e-6,
    )


def test_fit_forwards_the_flag_and_defaults_to_the_zero_start():
    """A zero learning rate leaves the weights at whatever the start put there."""
    off, df = _mixed_flow_and_df()
    off.fit(df, epochs=1, batch_size=400, learning_rate=0.0)
    assert torch.allclose(
        off.nodes["x1"].intercept.theta.detach(),
        torch.zeros_like(off.nodes["x1"].intercept.theta),
    )

    on, df = _mixed_flow_and_df()
    on.fit(df, epochs=1, batch_size=400, learning_rate=0.0, marginal_init=True)
    np.testing.assert_allclose(
        on.nodes["x1"].intercept.theta.detach().numpy(),
        on.nodes["x1"].likelihood.marginal_init_theta(df["x1"].to_numpy()).numpy(),
        atol=1e-6,
    )


def test_a_second_fit_continues_instead_of_restarting_at_the_marginal():
    """The start rides on calibration's guard, so a schedule's later phase trains on.

    Were it re-applied, the second phase would begin where the first did and
    land on the same weights; it must not.
    """
    flow, df = _mixed_flow_and_df()
    flow.fit(df, epochs=2, batch_size=400, marginal_init=True)
    after_first = flow.nodes["x1"].intercept.theta.detach().clone()
    flow.fit(df, epochs=2, batch_size=400, marginal_init=True)
    after_second = flow.nodes["x1"].intercept.theta.detach()
    assert not torch.allclose(after_second, after_first)


@pytest.mark.slow
def test_marginal_init_is_pure_init_same_optimum(ls_chain):
    """A marginal-init fit and a default fit converge to the same NLL — proving
    it only moves the starting point, not the optimum.
    """
    obs = ls_chain["draw"](5000, 11)[["x1", "x2"]]
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(LS("x1"))}

    def converged_nll(marginal_init):
        flow = CausalFlowDAG(spec, seed=0)
        flow._calibrate(obs, marginal_init=marginal_init)
        flow.fit(obs, epochs=1500, learning_rate=1e-2, batch_size=512, seed=0)
        return sum(flow.nll(obs).values())

    np.testing.assert_allclose(converged_nll(True), converged_nll(False), atol=1e-2)


def test_marginal_init_does_not_reset_a_loaded_model(tmp_path):
    """A loaded model is trained, so re-fitting must not re-initialize it.

    The ``calibrated`` flag is a buffer, so it travels in the checkpoint; a
    second ``fit`` is a no-op on the start.
    """
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"y": rng.integers(0, 4, 400).astype(float)})
    flow = CausalFlowDAG({"y": OrdinalNode(4)}, seed=0)
    flow.fit(df, epochs=5, learning_rate=1e-2, batch_size=128, seed=0)
    flow.save(tmp_path / "m.pt")
    loaded = CausalFlowDAG.load(tmp_path / "m.pt")

    before = loaded.nodes["y"].intercept.theta.detach().clone()
    loaded._calibrate(df)
    loaded.fit(df, epochs=1, learning_rate=0.0, batch_size=128)
    assert torch.equal(before, loaded.nodes["y"].intercept.theta.detach())


def test_bernstein_marginal_init_follows_the_empirical_marginal():
    """A column beats the linear map on a skewed and on a bimodal marginal.

    Both starts are pure initializations, so the check is the NLL *at the
    start*: the empirical one must be strictly better, and the linear one
    must still be what a call without a column returns.
    """
    rng = np.random.default_rng(0)
    columns = {
        "lognormal": rng.lognormal(0.0, 1.0, 4000),
        "bimodal": np.r_[rng.normal(-3, 0.4, 2000), rng.normal(3, 0.4, 2000)],
    }
    for name, column in columns.items():
        df = pd.DataFrame({"x": column})
        flow = CausalFlowDAG({"x": ContinuousNode()}, seed=0)
        flow._calibrate(df)
        linear = flow.nodes["x"].likelihood.marginal_init_theta(None)
        flow.nodes["x"].intercept.marginal_start(linear)
        nll_linear = float(sum(flow.nll(df).values()))

        flow = CausalFlowDAG({"x": ContinuousNode()}, seed=0)
        flow._calibrate(df, marginal_init=True)
        empirical = flow.nodes["x"].intercept.theta.detach()
        assert float(sum(flow.nll(df).values())) < nll_linear - 0.2, name
        assert not torch.allclose(empirical, linear)

    ut = Bernstein()
    ut.set_range(1.0, 1.0)
    np.testing.assert_allclose(
        ut.marginal_init_theta(np.ones(10)).numpy(),
        ut.marginal_init_theta(None).numpy(),
        atol=1e-6,
    )
