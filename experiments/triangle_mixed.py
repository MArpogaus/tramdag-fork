"""Replicate the paper's mixed-data triangle experiments (Sec. 6.2, App. C.4).

Same DAG as the continuous triangle, but ``x3`` is ordinal with 4 levels, so
its conditional is an ordered-logit model with cutpoints.

**Sign convention.** The paper ADDS the ordinal shift, the flow SUBTRACTS
it, so the fitted weights converge to the negated paper values: -0.2 on x1
and +0.3 on x2 (linear DGP). The App. C.4 odds-ratio check is free of that
convention: ``exp(beta12_hat)`` predicts how the odds of ``x2 <= c`` change
when x1 is raised by one unit in the DGP, and both sides are measured here.

Outputs: the coefficient trajectories (Fig. 19), the complex-shift overlay
for ``cs`` variants, the observational plus ``do(x1)`` distributions
(Fig. 9/20), and the odds-ratio check.

Usage (from experiments/):

```
uv run python -m triangle_mixed linear-ls
```
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import (
    cli,
    figure_specs,
    load_variant,
    make_output_dir,
    save_metrics,
    write_report,
)
from helpers import finish, fit_triangle, level_bars
from simulations.triangle import TriangleMixed


# %% public functions ------------------------------------------------------------------
def odds_below(values, threshold: float) -> float:
    """Give the odds that a variable is at or below a threshold."""
    probability = float((values <= threshold).mean())
    return probability / (1.0 - probability)


def dgp_odds_ratio(generator, threshold: float, n: int, seed: int) -> float:
    """Measure the DGP's odds ratio for ``x2 <= threshold`` under ``x1 += 1``.

    The same latent draw is used with and without the shift, so the ratio
    is a clean intervention effect and not sampling noise.
    """
    rng = np.random.default_rng(seed)
    latents = generator.draw_latents(n, rng)
    observed = generator.simulate(latents=latents)
    shifted = generator.simulate(
        latents=latents, do={"x1": observed["x1"].to_numpy() + 1.0}
    )
    return odds_below(shifted["x2"], threshold) / odds_below(observed["x2"], threshold)


def counterfactual_pmf_from_flow(flow, factual, do, draws, seed, levels):
    """Average the flow's counterfactual level over repeated abductions.

    An ordinal latent is only interval-identified, so ``abduct`` draws it from
    the truncated logistic and one pass gives one *sample* of the
    counterfactual level. Averaging many passes turns that into the per-row
    distribution, which is the object the analytic truth can be compared to.
    The rows are tiled ``draws`` times, so it is one abduction and one sample.
    """
    n = len(factual)
    tiled = pd.concat([factual] * draws, ignore_index=True)
    latents = flow.abduct(tiled, seed=seed)
    sampled = flow.sample(do=do, u=latents)["x3"].to_numpy().astype(int)
    counts = np.zeros((n, levels))
    np.add.at(counts, (np.tile(np.arange(n), draws), sampled), 1.0)
    return counts / draws


def score_counterfactuals(
    flow, generator, config
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Score the flow's ordinal counterfactuals against what is identifiable.

    The paper's App. B (Fig. 10) makes the point that an individual
    counterfactual is not identified for a variable produced by interval
    censoring. So the flow is not scored against the realised counterfactual
    level (nothing could get that right) but against the exact
    counterfactual *distribution*.

    Two reference points come with the P(true level) score, because that score
    is **not** maximized by the truth. Scoring the analytic law itself gives
    ``E[p_true] = E[sum_i p_i^2]``: what a model that knew the identifiable
    distribution exactly would score. The largest *expected* score is
    ``E[max_i p_i]``, from always naming the modal level, a strictly worse
    *distribution* estimate that this score nonetheless rewards.

    Both are expectations, and this metric is one finite draw of ``cf_n`` rows,
    so neither is a per-run ceiling: one draw of the mode predictor itself
    can score above its own expectation. Read them as
    reference points a run should sit between, and read
    ``cf_pmf_tv_vs_analytic`` as the metric that cannot be gamed by sharpening
    a prediction: a flow slightly above the analytic reference is sharper than
    the identifiable law, not better than it.
    """
    do = {"x1": config["do_x1"]}
    factual, realised = generator.counterfactual_pair(config["cf_n"], do)
    analytic = generator.true_counterfactual_pmf(factual, do)
    flow_pmf = counterfactual_pmf_from_flow(
        flow, factual, do, config["cf_draws"], config["cf_seed"], config["levels"]
    )

    rows = np.arange(len(factual))
    true_level = realised["x3"].to_numpy().astype(int)
    metrics = {
        "cf_pmf_tv_vs_analytic": float(
            0.5 * np.abs(flow_pmf - analytic).sum(axis=1).mean()
        ),
        "cf_prob_true_level_flow": float(flow_pmf[rows, true_level].mean()),
        "cf_prob_true_level_analytic": float(analytic[rows, true_level].mean()),
        "cf_prob_true_level_mode_bound": float(analytic.max(axis=1).mean()),
    }
    print(
        f"ordinal counterfactuals ({config['cf_n']} rows, "
        f"{config['cf_draws']} abduction draws):"
    )
    print(
        f"  P(true level): flow {metrics['cf_prob_true_level_flow']:.3f}, "
        f"analytic law {metrics['cf_prob_true_level_analytic']:.3f}, "
        f"mode bound {metrics['cf_prob_true_level_mode_bound']:.3f}"
    )
    total_variation = metrics["cf_pmf_tv_vs_analytic"]
    print(f"  total-variation from the analytic law: {total_variation:.3f}")
    return metrics, flow_pmf, analytic


def plot_counterfactual_pmfs(flow_pmf, analytic, path, title):
    """Compare the two counterfactual distributions, averaged per level."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    level_bars(
        ax,
        analytic.mean(0),
        flow_pmf.mean(0),
        labels=("identifiable truth", "flow (averaged abductions)"),
    )
    ax.set_xlabel("counterfactual $x_3$")
    ax.set_ylabel("probability")
    ax.set_title(title)
    ax.legend(fontsize=8)
    finish(fig, path)


def run(variant: str) -> dict:
    """Run one variant end to end and give its metrics."""
    config = load_variant(__file__, variant)
    out = make_output_dir(__file__, f"triangle-mixed-{variant}")
    figs = figure_specs(config)

    generator = TriangleMixed(f=config["f"], seed=config["dgp_seed"])
    flow, metrics, figures, truths = fit_triangle(
        generator,
        config,
        out,
        figs,
        (
            f"fitting triangle-mixed/{config['f']} with a {config['shift']} shift "
            f"on n={config['n_train']} for {config['fit_kwargs']['epochs']} epochs ..."
        ),
        ordinal_levels={"x3": config["levels"]},
    )

    threshold = config["odds_ratio_threshold"]
    predicted = float(np.exp(metrics["beta12"]))
    measured = dgp_odds_ratio(
        generator, threshold, config["odds_ratio_n"], config["odds_ratio_seed"]
    )
    metrics["odds_ratio_predicted"] = predicted
    metrics["odds_ratio_dgp"] = measured
    print(
        f"C.4 odds ratio for odds(x2 <= {threshold}) under do(x1 += 1): "
        f"predicted {predicted:.2f}, DGP {measured:.2f}, "
        f"theory exp(2) = {np.exp(2.0):.2f}"
    )

    cf_metrics, flow_pmf, analytic_pmf = score_counterfactuals(flow, generator, config)
    metrics.update(cf_metrics)
    plot_counterfactual_pmfs(
        flow_pmf,
        analytic_pmf,
        out / "plots" / "counterfactual_pmf.png",
        figs["counterfactual_pmf.png"]["title"],
    )
    figures.append("counterfactual_pmf.png")

    save_metrics(out, metrics)
    write_report(
        out,
        f"triangle-mixed: f = {config['f']}, {config['shift']} shift",
        f"Paper Sec. 6.2, App. C.4 and App. B: the triangle with an ordinal x3 "
        f"(cutpoints {generator.theta.tolist()}) and f = {config['f']} on the "
        f"x2 -> x3 edge, fitted with a {config['shift']} shift. Coefficients are "
        "in the flow's sign convention, the odds ratio is convention-free.",
        metrics,
        {name: figs[name] for name in figures},
        truths={
            **truths,
            "mean_x3_flow_do_x1": metrics["mean_x3_dgp_do_x1"],
            "odds_ratio_predicted": float(np.exp(2.0)),
            "odds_ratio_dgp": float(np.exp(2.0)),
            "cf_prob_true_level_flow": metrics["cf_prob_true_level_analytic"],
        },
    )
    print(f"-> {out}")
    return metrics


# %% main ------------------------------------------------------------------------------
if __name__ == "__main__":
    run(cli(__file__, __doc__))
