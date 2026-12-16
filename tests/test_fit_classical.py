"""Tests for CausalFlowDAG.fit_classical — deterministic float64 L-BFGS for
all-`ls` models.

Fast tests (guard, determinism, dtype round-trip, coefficient recovery) run
on PR CI; the statsmodels-equivalence and Adam-agreement tests are marked
`slow`. The DGP is the inline all-`ls` chain from conftest, whose outcome
node is a proportional-odds model by construction — which is what makes the
classical comparisons exact.
"""

# %% imports ---------------------------------------------------------------------------
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from tramdag import CS, LS, CausalFlowDAG, ContinuousNode, I, OrdinalNode, fitting

pytestmark = pytest.mark.filterwarnings("ignore:fit_classical did not converge")


# %% private functions -----------------------------------------------------------------
def _ls_spec() -> dict:
    """The in-class spec of the all-``ls`` chain: every edge a linear shift."""
    return {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(LS("x1")),
        "t": OrdinalNode(2, LS("x1") + LS("x2")),
        "y": OrdinalNode(4, LS("x1") + LS("x2") + LS("t")),
    }


def _draw_stall() -> pd.DataFrame:
    """Draw an ordinal outcome whose NLL stalls L-BFGS short of the optimum.

    Two parents sit on a large raw scale (``time``, ``lab``) and ``level`` 5
    has 15 of 1275 rows. The Hessian then spans about seven orders of
    magnitude. The outcome is not exactly proportional odds (``score`` and
    ``lab`` enter non-linearly), as in a real cohort.
    """
    rng = np.random.default_rng(0)
    n = 1275
    age = rng.normal(70, 10, n)
    level = rng.choice(6, n, p=[0.45, 0.2, 0.15, 0.1, 0.09, 0.01])
    score = rng.gamma(2.0, 4.0, n)
    time = rng.gamma(4.0, 50.0, n)
    lab = rng.normal(130, 40, n)
    eta = (
        0.04 * (age - 70)
        + np.array([0.0, 0.5, 1.0, 1.4, 1.8, 3.0])[level]
        + 0.12 * score
        + 0.02 * score**1.5
        + 0.004 * time
        + 0.00005 * (lab - 100) ** 2
    )
    y = np.digitize(eta + rng.logistic(size=n), [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5])
    return pd.DataFrame(
        {"age": age, "level": level, "score": score, "time": time, "lab": lab, "y": y}
    )


# %% public functions ------------------------------------------------------------------
def test_rejects_non_all_ls():
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(CS("x1"))}
    flow = CausalFlowDAG(spec)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x1": rng.standard_normal(50), "x2": rng.standard_normal(50)})
    with pytest.raises(ValueError, match="all-`ls`"):
        flow.fit_classical(df)


def test_rejects_ci_too():
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(I("x1"))}
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x1": rng.standard_normal(50), "x2": rng.standard_normal(50)})
    with pytest.raises(ValueError, match="requires an all-`ls` spec"):
        CausalFlowDAG(spec).fit_classical(df)


def test_same_seed_is_bit_identical(ls_chain):
    """No minibatching/shuffling -> deterministic given the same init."""
    obs = ls_chain["draw"](1500, 0)
    coefs = []
    for _ in range(2):
        torch.manual_seed(7)
        flow = CausalFlowDAG(_ls_spec())
        flow.fit_classical(obs, max_iter=100)
        coefs.append(flow.ls_coefficients()["y"]["t"].copy())
    np.testing.assert_array_equal(coefs[0], coefs[1])


def test_dtype_round_trip_and_usable(ls_chain):
    """Model is float32 before and after; usable for pmf/sample afterwards."""
    obs = ls_chain["draw"](1500, 1)
    torch.manual_seed(0)
    flow = CausalFlowDAG(_ls_spec())
    assert next(flow.parameters()).dtype == torch.float32
    rep = flow.fit_classical(obs, max_iter=75)
    assert next(flow.parameters()).dtype == torch.float32
    assert {"converged", "final_nll", "coefficients", "seconds", "nodes"} <= rep.keys()
    node_keys = {"n_iter", "stop_reason", "grad_norm", "final_nll", "coefficients"}
    assert node_keys <= rep["nodes"]["y"].keys()
    assert flow.pmf(obs.head(5), "y").shape == (5, 4)
    assert flow.sample(10, seed=0).shape == (10, 4)


def test_the_flow_holds_the_reported_coefficients_rounded_to_float32(ls_chain):
    """The report keeps the float64 fit; the float32 model holds it rounded."""
    obs = ls_chain["draw"](800, 3)
    flow = CausalFlowDAG(_ls_spec(), seed=0)
    rep = flow.fit_classical(obs)
    for node, coefs in rep["coefficients"].items():
        for parent, value in coefs.items():
            assert value.dtype == np.float64
            held = flow.ls_coefficients()[node][parent]
            np.testing.assert_array_equal(held, value.astype(np.float32))


def test_continuous_only_all_ls_recovers_the_true_shift(ls_chain):
    """An all-continuous all-ls spec fits and lands on the DGP coefficient."""
    df = ls_chain["draw"](4000, 2)[["x1", "x2"]]
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(LS("x1"))}
    torch.manual_seed(0)
    flow = CausalFlowDAG(spec)
    rep = flow.fit_classical(df, max_iter=200)
    assert np.isfinite(rep["final_nll"])
    beta = float(flow.ls_coefficients()["x2"]["x1"][0])
    assert beta == pytest.approx(ls_chain["truth"]["beta_x2_x1"], abs=0.15)


def test_max_iter_and_history_size_reach_the_solver(ls_chain):
    """max_iter caps the L-BFGS iterations the report counts."""
    obs = ls_chain["draw"](800, 3)
    rep = CausalFlowDAG(_ls_spec(), seed=0).fit_classical(
        obs, max_iter=10, history_size=7
    )
    assert 0 < rep["nodes"]["y"]["n_iter"] <= 10
    assert rep["converged"] is False
    with pytest.raises(TypeError):
        CausalFlowDAG(_ls_spec(), seed=0).fit_classical(obs, not_a_kwarg=1)


def test_a_stalled_line_search_does_not_count_as_converged(ls_chain):
    """Stopping early is not arriving: a short budget stalls on the same tolerance.

    A fit that gives up after a handful of iterations, far from the optimum,
    stops on "tolerance" but must not report convergence.
    """
    obs = ls_chain["draw"](800, 3)
    with pytest.warns(UserWarning, match="did not converge"):
        rep = CausalFlowDAG(_ls_spec(), seed=0).fit_classical(obs, max_iter=6)
    rep = rep["nodes"]["y"]
    assert rep["stop_reason"] in ("tolerance", "max_iter", "max_eval")
    assert rep["converged"] is False
    assert rep["grad_norm"] > 1e-2


def test_a_converged_fit_does_not_warn():
    rng = np.random.default_rng(0)
    x1 = rng.standard_normal(1000)
    df = pd.DataFrame({"x1": x1, "x2": 0.8 * x1 + rng.logistic(size=1000)})
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(LS("x1"))}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rep = CausalFlowDAG(spec, seed=0).fit_classical(df)
    assert rep["converged"] is True


@pytest.mark.parametrize("max_iter", [5, 50, 2000])
def test_the_report_keeps_its_two_flags_consistent(ls_chain, max_iter):
    """``stop_reason`` names the limit that ended it; both gate ``converged``."""
    obs = ls_chain["draw"](800, 3)
    flow_rep = CausalFlowDAG(_ls_spec(), seed=0).fit_classical(obs, max_iter=max_iter)
    for rep in flow_rep["nodes"].values():
        if rep["n_iter"] == max_iter:
            assert rep["stop_reason"] == "max_iter"
        else:
            assert rep["stop_reason"] in ("tolerance", "max_eval")
        if rep["converged"]:
            assert rep["stop_reason"] == "tolerance"
            assert rep["grad_norm"] <= 1e-2


def test_a_spent_evaluation_budget_is_not_a_tolerance_stop():
    """Line searches spend torch's ``max_eval`` before ``max_iter`` is reached."""
    rng = np.random.default_rng(1)
    x1 = 5 * rng.standard_normal(3000)
    df = pd.DataFrame({"x1": x1, "x2": 2 * x1 + rng.logistic(size=3000)})
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(LS("x1"))}
    torch.manual_seed(0)
    rep = CausalFlowDAG(spec).fit_classical(df, max_iter=3)["nodes"]["x2"]
    assert rep["n_iter"] < 3
    assert rep["stop_reason"] == "max_eval"
    assert rep["converged"] is False


def test_a_spline_intercept_at_a_kink_is_converged():
    """A spline NLL is only piecewise smooth, so its Hessian can be indefinite.

    At the fitted point the NLL rises along every eigenvector of the Hessian,
    also along those with negative eigenvalues, so the point is a minimum
    with a kink and not a saddle. No Newton step lowers the NLL there.
    """
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=1500)})
    flow = CausalFlowDAG({"x": ContinuousNode(I(transform="Spline"))}, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rep = flow.nodes["x"].fit_classical(df)
    assert rep["converged"] is True
    assert rep["stop_reason"] == "tolerance"


def test_the_newton_steps_share_the_iteration_budget():
    """Newton steps after L-BFGS count against ``max_iter``.

    Six collinear parents, one on a scale of about 200, make the Bernstein
    NLL converge only linearly under Newton steps. L-BFGS stops on its own
    after 191 iterations, so a budget of 200 runs out in the Newton steps.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 1)) + 0.3 * rng.normal(size=(2000, 6))
    x[:, 0] *= 200
    df = pd.DataFrame(x, columns=[f"x{i}" for i in range(6)])
    df["c"] = 0.3 * x[:, :3].sum(axis=1) + rng.logistic(size=2000)
    spec = {f"x{i}": ContinuousNode() for i in range(6)}
    spec["c"] = ContinuousNode(sum((LS(f"x{i}") for i in range(1, 6)), LS("x0")))
    with pytest.warns(UserWarning, match="did not converge"):
        rep = CausalFlowDAG(spec, seed=0).nodes["c"].fit_classical(df, max_iter=200)
    assert rep["stop_reason"] == "max_iter"
    assert rep["n_iter"] == 200
    assert rep["converged"] is False
    assert rep["decrement"] > fitting.DECREMENT_TOL


def test_an_ill_conditioned_ordinal_fit_reaches_the_r_optimum():
    """fit_classical reaches R's proportional-odds MLE where L-BFGS stalls.

    The reference is ``MASS::polr(factor(y) ~ age + factor(level) + score +
    time + lab, control = list(reltol = 1e-15))`` on the rows of
    ``_draw_stall`` (R 4.5.3, MASS 7.3.66). ``tram::Polr`` 1.4.7 on the same
    rows agrees with it to 6.3e-5 in the coefficients and 2.6e-10 in the mean
    NLL. The NLL bound sits just above that agreement. The weakly identified
    ``level[5]`` contrast lands 3.5e-4 from polr on the Windows CI runner and
    1.4e-5 on Linux, so the coefficient bound is 1e-3. L-BFGS alone stopped
    6.4e-5 above this NLL, with the ``level[5]`` contrast at 2.48.
    """
    df = _draw_stall()
    spec = {
        "age": ContinuousNode(),
        "level": OrdinalNode(6),
        "score": ContinuousNode(),
        "time": ContinuousNode(),
        "lab": ContinuousNode(),
        "y": OrdinalNode(
            7, LS("age") + LS("level") + LS("score") + LS("time") + LS("lab")
        ),
    }
    rep = CausalFlowDAG(spec, seed=0).nodes["y"].fit_classical(df)
    coefs = rep["coefficients"]
    w = coefs["level"].ravel()
    fitted = {
        "age": coefs["age"][0],
        "score": coefs["score"][0],
        "time": coefs["time"][0],
        "lab": coefs["lab"][0],
        **{f"level[{k}]": w[k] - w[0] for k in range(1, 6)},
    }
    polr = {
        "age": 0.04010988684,
        "level[1]": 0.6813326904,
        "level[2]": 1.077043920,
        "level[3]": 1.292667491,
        "level[4]": 1.800885529,
        "level[5]": 2.656473502,
        "score": 0.2065914806,
        "time": 0.003984036509,
        "lab": 0.002231438710,
    }
    assert rep["converged"] is True
    assert rep["final_nll"] == pytest.approx(2059.0944331980 / 1275, abs=1e-9)
    for name, value in polr.items():
        assert fitted[name] == pytest.approx(value, abs=1e-3), name


@pytest.mark.slow
def test_matches_statsmodels_mle(ls_chain):
    """fit_classical reaches the classical proportional-odds MLE.

    The outcome node of an all-``ls`` flow *is* an ordered-logit model, so
    this is an equality claim against independent software, not a
    tolerance-tuned similarity: every coefficient must match statsmodels'
    OrderedModel on the same design matrix.
    """
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    obs = ls_chain["draw"](4000, 4)
    torch.manual_seed(7)
    flow = CausalFlowDAG(_ls_spec())
    X = flow.design_matrix(obs, "y", drop_first=True)
    res = OrderedModel(obs["y"].astype(int), X, distr="logit").fit(
        method="bfgs", disp=False
    )
    flow.fit_classical(obs)
    coefs = flow.ls_coefficients()["y"]
    assert float(coefs["x1"][0]) == pytest.approx(res.params["x1"], abs=0.01)
    assert float(coefs["x2"][0]) == pytest.approx(res.params["x2"], abs=0.01)
    w_t = np.asarray(coefs["t"]).ravel()
    assert (w_t[1] - w_t[0]) == pytest.approx(res.params["t[1]"], abs=0.03)
    tr = ls_chain["truth"]
    assert res.params["x1"] == pytest.approx(tr["beta_y_x1"], abs=0.15)
    assert res.params["t[1]"] == pytest.approx(tr["beta_y_t"], abs=0.20)


@pytest.mark.slow
def test_agrees_with_adam_mle(ls_chain):
    """Classical and (converged, no-early-stop) Adam reach the same optimum.

    Only the CONTINUOUS edge is unique here — the ordinal outcome's
    Adam==statsmodels and classical==statsmodels equivalences are pinned
    fast elsewhere — so the spec is the two-node chain. Tolerance 0.03 on
    the inline ls_chain DGP.
    """
    obs = ls_chain["draw"](2000, 5)[["x1", "x2"]]
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(LS("x1"))}
    torch.manual_seed(0)
    fa = CausalFlowDAG(spec)
    for ep, lr in [(1500, 1e-2), (800, 1e-3)]:
        fa.fit(obs, epochs=ep, learning_rate=lr, batch_size=256)
    torch.manual_seed(0)
    fc = CausalFlowDAG(spec)
    fc.fit_classical(obs)
    a = float(fa.ls_coefficients()["x2"]["x1"][0])
    c = float(fc.ls_coefficients()["x2"]["x1"][0])
    assert a == pytest.approx(c, abs=0.03), f"x2<-x1: {a} vs {c}"
