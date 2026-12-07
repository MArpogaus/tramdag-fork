"""Replicate the paper's continuous-triangle experiments (Sec. 6.1, App. C.3).

The DGP is ``x1 -> x2 -> x3 <- x1`` with every conditional a logistic-latent
flow, ``h(x3|x1,x2) = 0.63 x3 - 0.2 x1 - f(x2)``. Two model families are
fitted, chosen by the variant:

- ``ls`` — the x2 -> x3 edge is a linear shift. Correct only for the linear
  DGP, where the true weight is +0.3; for a nonlinear ``f`` the linear
  weight is the best linear approximation, so no true value is plotted.
- ``cs`` — the edge is a complex shift, which must converge to ``-f(x2)``
  up to an additive constant (paper Fig. 7 right).

Outputs: the coefficient trajectories (Fig. 14/15), the complex-shift
overlay (Fig. 7 right / 17 left / 18 right) and the observational plus
``do(x1)`` distributions (Fig. 16/17).

Usage (from experiments/):

```
uv run python -m triangle atan-cs
```
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

from common import (
    cli,
    figure_specs,
    load_variant,
    make_output_dir,
    save_metrics,
    write_report,
)
from helpers import fit_triangle
from simulations.triangle import TriangleContinuous


# %% public functions ------------------------------------------------------------------
def run(variant: str) -> dict:
    """Run one variant end to end and give its metrics."""
    config = load_variant(__file__, variant)
    out = make_output_dir(__file__, f"triangle-{variant}")
    figs = figure_specs(config)

    generator = TriangleContinuous(f=config["f"], seed=config["dgp_seed"])
    _, metrics, figures, truths = fit_triangle(
        generator,
        config,
        out,
        figs,
        (
            f"fitting triangle/{config['f']} with a {config['shift']} shift on "
            f"n={config['n_train']} for {config['fit_kwargs']['epochs']} epochs "
            f"at lr {config['learning_rate']:g} ..."
        ),
        ordinal_levels={},
    )

    save_metrics(out, metrics)
    write_report(
        out,
        f"triangle: f = {config['f']}, {config['shift']} shift",
        f"Paper Sec. 6.1 and App. C.3: the continuous triangle x1 -> x2 -> x3 <- x1 "
        f"with f = {config['f']} on the x2 -> x3 edge, fitted with a "
        f"{config['shift']} shift. True beta12 = {truths['beta12']:+.1f}, "
        f"beta13 = {truths['beta13']:+.1f}.",
        metrics,
        {name: figs[name] for name in figures},
        truths={**truths, "mean_x3_flow_do_x1": metrics["mean_x3_dgp_do_x1"]},
    )
    print(f"-> {out}")
    return metrics


# %% main ------------------------------------------------------------------------------
if __name__ == "__main__":
    run(cli(__file__, __doc__))
