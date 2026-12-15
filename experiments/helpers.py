"""Helpers shared by the paper replications.

One fit call with a per-epoch read-out, the triangle spec pieces and the
figure styles below are specific to these experiments; what every script
shares (config loading, output directories, reports) lives in
``experiments/common.py``.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import time
from functools import partial
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import gaussian_kde

from tramdag import CausalFlowDAG, spec_from_dict
from tramdag.callbacks import Callback
from tramdag.plots import plot_dag, plot_marginals, plot_training


# %% public functions ------------------------------------------------------------------
def framework_figures(flow: CausalFlowDAG, df, out: Path, figs: dict, seed) -> list:
    """Draw the package's own figures of a fitted flow into ``plots/``.

    The DAG as declared, the training curves and the observed-against-sampled
    marginals of ``df``; titles come from the variant's ``figures``. Gives
    the file names, in report order.
    """
    names = ["dag.png", "training.png", "marginals.png"]
    plot_dag(flow.spec, path=out / "plots" / names[0], title=figs[names[0]]["title"])
    plot_training(flow, path=out / "plots" / names[1], title=figs[names[1]]["title"])
    plot_marginals(
        flow,
        df,
        seed=seed,
        colors=("C0", "C3"),
        path=out / "plots" / names[2],
        title=figs[names[2]]["title"],
    )
    plt.close("all")
    return names


def fit_paper(train, val, config: dict, out: Path, record=None):
    """Fit the way the paper's R code does, node by node, with per-epoch read-out.

    ``summerof24/*.R`` calls Keras ``fit(epochs = 1)`` in a loop over one
    compiled model and reads the ``beta`` layer after every epoch;
    ``comparison/utils.R`` takes one full-batch step per epoch and reduces the
    learning rate when the summed validation NLL plateaus
    (``update_learning_rate``: factor, patience, min_lr, strict ``<``). Here
    every node fits on its own, so the plateau rule is torch's own
    ``ReduceLROnPlateau`` on each node's validation NLL, stepped from the
    epoch callback on ``node.history["val"]``, which is also where the
    coefficients are read.

    The whole model and every training number come from the config (the
    experiments' blueprint): ``config["spec"]`` is the serialized DAG
    (``spec_from_dict``), ``config["flow_kwargs"]`` construct the flow and
    ``config["fit_kwargs"]`` go into ``flow.fit`` verbatim. ``train`` and
    ``val`` come from the caller: separate draws where the reference draws
    them (the triangle scripts, vaca), the frozen X.csv with ``val = train``
    where it does that (carefl_fig5.r). ``config["marginal_init"]`` says
    whether calibration also starts the simple intercepts at their
    empirical marginals (the reference has no such start).
    The fitted flow is saved to ``out / "flow.pt"``. ``record(node)``, when
    given, reads the node's coefficients after each of its epochs; the
    trajectory joins the nodes by epoch, a stopped node repeating its last
    values (the coefficient trajectories of paper Fig. 14, 15 and 19).

    Returns
    -------
    tuple
        ``(flow, trajectory, fit_seconds)`` — the last is the
        wall-clock of the ``fit`` call alone, the CI runtime tripwire.
    """
    flow = CausalFlowDAG(spec_from_dict(config["spec"]), **config["flow_kwargs"])
    plateau = config["schedule"] == "plateau"
    records: dict[str, list[dict]] = {name: [] for name in flow.order}

    class Plateau(Callback):
        def on_fit_begin(self, node, opt):
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt,
                factor=config["plateau_factor"],
                patience=config["plateau_patience"] - 1,
                threshold=config["min_delta"],
                threshold_mode="abs",
                min_lr=config["plateau_min_lr"],
            )

        def on_epoch_end(self, node, epoch, opt):
            self.scheduler.step(node.history["val"][-1])

    class Record(Callback):
        def on_epoch_end(self, node, epoch, opt):
            records[node.name].append(record(node))

    def callbacks():
        cbs = [Plateau()] if plateau else []
        if record is not None:
            cbs.append(Record())
        return cbs

    t0 = time.perf_counter()
    flow.fit(
        train,
        validation_data=val if plateau else None,
        learning_rate=config["learning_rate"],
        callbacks={name: callbacks() for name in flow.order},
        marginal_init=config["marginal_init"],
        **config["fit_kwargs"],
    )
    fit_seconds = round(time.perf_counter() - t0, 1)
    flow.save(out / "flow.pt")
    epochs = max(len(r) for r in records.values())
    trajectory = [
        {"epoch": e + 1}
        | {
            k: v
            for r in records.values()
            if r
            for k, v in r[min(e, len(r) - 1)].items()
        }
        for e in range(epochs)
    ]
    return flow, trajectory, fit_seconds


def snapshot(node, shift: str) -> dict:
    """Read the triangle's linear-shift coefficients out of a node mid-training."""
    keys = {("x2", "x1"): "beta12", ("x3", "x1"): "beta13"}
    if shift == "ls":
        keys[("x3", "x2")] = "beta23"
    return {
        key: float(node.ls_coefficients()[parent][0])
        for (child, parent), key in keys.items()
        if child == node.name
    }


def true_coefficients(generator, config: dict) -> dict:
    """Give the true linear-shift weights this variant can be scored on.

    Read from the generator's ``flow_expectations``, in the flow's sign
    convention (an ordinal node subtracts its shift, so the paper's +0.2 /
    -0.3 read -0.2 / +0.3 here). ``beta23`` only has a true value for the
    linear DGP with an ``ls`` model; a nonlinear ``f`` fitted linearly has
    no true weight, and a ``cs`` model has no weight.
    """
    expected = generator.flow_expectations()
    truths = {
        "beta12": expected["w_x2_from_x1"],
        "beta13": expected["w_x3_from_x1"],
    }
    if config["shift"] == "ls" and "w_x3_from_x2" in expected:
        truths["beta23"] = expected["w_x3_from_x2"]
    return truths


def cs_curve_error(
    flow: CausalFlowDAG, generator, config: dict, out: Path, title
) -> float:
    """Plot the fitted x3 complex shift against the true curve, give the max error."""
    grid = np.linspace(config["grid_low"], config["grid_high"], config["grid_points"])
    fitted = flow.shift_curve("x3", "x2", grid)
    return plot_cs_curve(
        grid,
        fitted=fitted,
        true=generator.true_shift_curve(grid),
        path=out / "plots" / "cs_curve.png",
        title=title,
    )


def compare_do_x1(
    generator, flow: CausalFlowDAG, config: dict, out: Path, ordinal_levels, title
) -> dict:
    """Compare the observational and ``do(x1)`` distributions, DGP vs flow.

    Writes ``plots/distributions.png`` (paper Fig. 9/16/17/20) and gives the
    ``do(x1)`` mean of x3 under both.
    """
    do_query = f"do(x1={config['do_x1']:+.0f})"
    n, seed = config["n_compare"], config["sample_seed"]
    dgp_samples = {
        "Obs": generator.observational(n, seed_offset=5),
        do_query: generator.interventional(n, {"x1": config["do_x1"]}),
    }
    flow_samples = {
        "Obs": flow.sample(n, seed=seed),
        do_query: flow.sample(n, do={"x1": config["do_x1"]}, seed=seed),
    }
    plot_hist_grid(
        dgp_samples,
        flow_samples,
        out / "plots" / "distributions.png",
        title,
        ordinal_levels,
        config["hist_bins"],
    )
    dgp_mean = float(dgp_samples[do_query]["x3"].mean())
    flow_mean = float(flow_samples[do_query]["x3"].mean())
    return {
        "mean_x3_dgp_do_x1": dgp_mean,
        "mean_x3_flow_do_x1": flow_mean,
        "mean_x3_abs_err_do_x1": abs(flow_mean - dgp_mean),
    }


def fit_triangle(
    generator, config: dict, out: Path, figs: dict, announcement: str, ordinal_levels
) -> tuple:
    """Fit one triangle variant and produce the figures and metrics every one shares.

    Draws the train and validation samples from ``generator``, fits, draws
    the framework figures and the coefficient trajectories, reads the final
    coefficients, the x3 validation NLL and the fit time, then the complex
    shift curve for a ``cs`` variant and the ``do(x1)`` comparison. The
    caller adds what differs between the families.

    Returns
    -------
    tuple
        ``(flow, metrics, figures, truths)``: the fitted flow, the metrics
        so far, the figure file names in report order and the true
        coefficients.
    """
    print(announcement)
    train = generator.observational(config["n_train"])
    val = generator.observational(config["n_val"], seed_offset=1)
    flow, trajectory, fit_seconds = fit_paper(
        train,
        val,
        config,
        out,
        record=partial(snapshot, shift=config["shift"]),
    )

    figures = framework_figures(flow, val, out, figs, config["sample_seed"])
    truths = true_coefficients(generator, config)
    plot_trajectories(
        trajectory,
        truths,
        out / "plots" / "coefficients.png",
        figs["coefficients.png"]["title"],
    )
    figures.append("coefficients.png")

    metrics = {key: value for key, value in trajectory[-1].items() if key != "epoch"}
    metrics["val_nll_x3"] = float(flow.nll(val)["x3"])
    metrics["fit_seconds"] = fit_seconds

    if config["shift"] == "cs":
        metrics["cs_curve_max_abs_err"] = cs_curve_error(
            flow,
            generator,
            config,
            out,
            figs["cs_curve.png"]["title"],
        )
        figures.append("cs_curve.png")

    metrics.update(
        compare_do_x1(
            generator,
            flow,
            config,
            out,
            ordinal_levels=ordinal_levels,
            title=figs["distributions.png"]["title"],
        )
    )
    figures.append("distributions.png")
    return flow, metrics, figures, truths


def finish(fig, path: Path) -> None:
    """Lay out, save at 150 dpi, and close."""
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def continuous_density(ax, dgp, flow, grid_points: int) -> None:
    """Draw one panel as smoothed densities, the paper's Fig. 5 style.

    Gaussian kernel density estimates at Scott's bandwidth on a common grid,
    the DGP filled and the flow as a line.
    """
    low, high = np.quantile(dgp, [0.001, 0.999])
    grid = np.linspace(low, high, grid_points)
    ax.fill_between(grid, gaussian_kde(dgp)(grid), alpha=0.45, label="DGP")
    ax.plot(grid, gaussian_kde(flow)(grid), lw=1.8, label="flow", color="C3")


def continuous_hist(ax, dgp, flow, bins: int) -> None:
    """Draw one panel: the DGP histogram filled, the flow histogram stepped.

    The bins come from the DGP's 0.1%/99.9% quantiles.
    """
    low, high = np.quantile(dgp, [0.001, 0.999])
    if high - low < 1e-9:
        low, high = low - 1.0, high + 1.0
    edges = np.linspace(low, high, bins)
    ax.hist(dgp, bins=edges, density=True, alpha=0.45, label="DGP")
    ax.hist(
        flow,
        bins=edges,
        density=True,
        histtype="step",
        lw=1.8,
        color="C3",
        label="flow",
    )


def level_bars(ax, dgp_freq, flow_freq, labels=("DGP", "flow")) -> None:
    """Draw side-by-side level-frequency bars, one array per side."""
    levels = np.arange(len(dgp_freq))
    ax.bar(levels - 0.18, dgp_freq, width=0.36, alpha=0.6, label=labels[0])
    ax.bar(levels + 0.18, flow_freq, width=0.36, alpha=0.8, color="C3", label=labels[1])
    ax.set_xticks(levels)


def plot_trajectories(trajectory: list[dict], truths: dict, path: Path, title: str):
    """Coefficient-vs-epoch plot with dashed true values (paper Fig. 14/15/19)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = [snapshot["epoch"] for snapshot in trajectory]
    for i, key in enumerate(truths):
        ax.plot(
            epochs, [snapshot[key] for snapshot in trajectory], color=f"C{i}", label=key
        )
        ax.axhline(truths[key], color=f"C{i}", ls="--", lw=1)
    ax.set_xlabel("epoch")
    ax.set_ylabel("coefficient")
    ax.set_title(title)
    ax.legend()
    finish(fig, path)


def plot_cs_curve(grid, fitted, true, path: Path, title: str) -> float:
    """Overlay the fitted complex shift on the DGP's shift function.

    Both curves are anchored at the middle grid point, because a shift
    term is identified only up to an additive constant (it competes with
    the intercept). Gives the maximum absolute deviation after anchoring.
    """
    middle = len(grid) // 2
    anchored = fitted - fitted[middle] + true[middle]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(grid, true, "k-", lw=2, label="DGP  $-f(x_2)$")
    ax.plot(grid, anchored, "o", ms=3, color="C3", label="fitted CS")
    ax.set_xlabel("$x_2$")
    ax.set_ylabel("shift")
    ax.legend()
    ax.set_title(title)
    finish(fig, path)
    return float(np.max(np.abs(anchored - true)))


def plot_hist_grid(
    dgp_samples: dict,
    flow_samples: dict,
    path: Path,
    title: str,
    ordinal_levels: dict[str, int],
    bins: int,
) -> None:
    """Plot a grid of histograms, scenarios by variables.

    Each row is a scenario, for example ``Obs`` or ``do(x1=-1)``; each
    column is a variable. The DGP histogram is filled and the flow
    histogram stepped. This produces paper Fig. 9, 16, 17 right and 20.

    Parameters
    ----------
    dgp_samples, flow_samples : dict
        ``{scenario: DataFrame}``, the same scenarios in both; every
        column of the frames gets a column of panels.
    path : Path
        Where to write the figure.
    title : str
        Figure title.
    ordinal_levels : dict[str, int]
        Number of levels per ordinal column, for example ``{"x3": 4}``.
        Those are drawn as level frequencies instead of histograms. Pass
        an empty dict when every column is continuous.
    bins : int
        Number of histogram bin edges of a continuous panel.
    """
    scenarios = list(dgp_samples)
    columns = list(next(iter(dgp_samples.values())))
    fig, axes = plt.subplots(
        len(scenarios),
        len(columns),
        figsize=(3.2 * len(columns), 2.6 * len(scenarios)),
        squeeze=False,
    )
    for row, scenario in enumerate(scenarios):
        for col, column in enumerate(columns):
            ax = axes[row][col]
            dgp_values = dgp_samples[scenario][column]
            flow_values = flow_samples[scenario][column]
            if column in ordinal_levels:
                levels = np.arange(ordinal_levels[column])
                level_bars(
                    ax,
                    dgp_values.value_counts(normalize=True).reindex(
                        levels, fill_value=0
                    ),
                    flow_values.value_counts(normalize=True).reindex(
                        levels, fill_value=0
                    ),
                )
            else:
                continuous_hist(ax, dgp_values, flow_values, bins)
    for ax, column in zip(axes[0], columns, strict=True):
        ax.set_title(column)
    for ax_row, scenario in zip(axes, scenarios, strict=True):
        ax_row[0].set_ylabel(scenario)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(title)
    finish(fig, path)
