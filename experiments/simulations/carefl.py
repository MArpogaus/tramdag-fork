"""The CAREFL counterfactual benchmark DGP (Sick & Dürr, 2025, App. C.2).

Originally from Khemakhem et al. (2021, Fig. 5), used in the paper to
benchmark TRAM-DAG's L3 (counterfactual) queries (Fig. 6):

```
x1, x2 ~ Laplace(0, 1/sqrt(2))
x3 = x1 + 0.5 x2^3 + Laplace(0, 1/sqrt(2))
x4 = -x2 + 0.5 x1^2 + Laplace(0, 1/sqrt(2))
```

All-continuous additive-noise SCM, so individual counterfactuals are **analytic**
via noise abduction (no Monte Carlo): eps3 = x3 - x1 - 0.5 x2^3 and
eps4 = x4 + x2 - 0.5 x1^2 are recovered exactly, then the mutilated SCM is
re-evaluated. The paper's observation is the point with noise
``(2, 1.5, 1.4, -1)``; CAREFL's runner divides x3 and x4 by their sample
standard deviations (6.0104, 1.9114): the R code's ``xObs.csv`` is
``(2, 1.5, 0.8465, -0.2616)``, and in the SCM's own units that point is
``X_OBS = (2.00, 1.50, 5.0875, -0.5)``. The paper prints (2.00, 1.50, 0.81,
-0.28), slightly off that point — CAREFL's own text, not recomputed here.
Two queries are swept for
alpha in [-3, 3]:

    (i)  x3^cf  given do(x2 = alpha):  x1 + 0.5 alpha^3 + eps3
    (ii) x4^cf  given do(x1 = alpha): -x2 + 0.5 alpha^2 + eps4

CLI:

```
uv run python -m simulations.carefl --out data/carefl --seed 42 --n-obs 5000
```
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import DatasetDraws, clamp, parse_args, resolve_latents, write_dataset

# %% global variables ------------------------------------------------------------------
X_OBS = {"x1": 2.00, "x2": 1.50, "x3": 5.0875, "x4": -0.5}
ALPHA_GRID = np.round(np.linspace(-3.0, 3.0, 61), 4)
_SCALE = 1.0 / np.sqrt(2.0)


# %% public functions ------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    """Regenerate the frozen CSV files of this data-generating process."""
    args = parse_args("Generate the CAREFL benchmark data.", Path("data/carefl"), argv)
    gen = Carefl4(seed=args.seed)
    obs = gen.observational(args.n_obs)

    truth = {
        "source": "arXiv:2503.16206 App. C.2 (orig. Khemakhem 2021 Fig. 5)",
        "seed": args.seed,
        "n_obs": args.n_obs,
        "scm": {
            "x1": "Laplace(0, 1/sqrt(2))",
            "x2": "Laplace(0, 1/sqrt(2))",
            "x3": "x1 + 0.5*x2^3 + Laplace",
            "x4": "-x2 + 0.5*x1^2 + Laplace",
        },
        **gen.true_cf_curves(),
    }
    write_dataset(args.out, obs, truth)
    print(
        f"[carefl] n={len(obs)}  cf sanity: "
        f"x3_cf(do x2=1.5)={gen.true_counterfactual(X_OBS, {'x2': 1.5})['x3']:.3f} "
        f"(factual {X_OBS['x3']})"
    )


# %% public classes --------------------------------------------------------------------
@dataclass
class Carefl4(DatasetDraws):
    """SCM generator for the 4-variable CAREFL benchmark."""

    seed: int

    def draw_latents(self, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Draw the latent noise of every variable, ``n`` rows each."""
        return {
            k: rng.laplace(loc=0.0, scale=_SCALE, size=n)
            for k in ["x1", "x2", "x3", "x4"]
        }

    def simulate(
        self,
        n: int | None = None,
        *,
        rng: np.random.Generator | None = None,
        do: dict[str, float] | None = None,
        latents: dict[str, np.ndarray] | None = None,
    ) -> pd.DataFrame:
        """Simulate the SCM as in ``DatasetDraws.simulate``."""
        do = do or {}
        latents, n = resolve_latents(self, n, rng, latents)

        if "x1" in do:
            x1 = clamp(do["x1"], n)
        else:
            x1 = latents["x1"]

        if "x2" in do:
            x2 = clamp(do["x2"], n)
        else:
            x2 = latents["x2"]

        if "x3" in do:
            x3 = clamp(do["x3"], n)
        else:
            x3 = x1 + 0.5 * x2**3 + latents["x3"]

        if "x4" in do:
            x4 = clamp(do["x4"], n)
        else:
            x4 = -x2 + 0.5 * x1**2 + latents["x4"]

        return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4})

    @staticmethod
    def abduct_noise(obs: dict[str, float] | pd.DataFrame) -> dict[str, np.ndarray]:
        """Give the exact noise values consistent with an observation.

        The computation is vectorized, so ``obs`` can hold arrays.

        Parameters
        ----------
        obs : dict[str, float] | pd.DataFrame
            Observed values of ``x1`` to ``x4``.

        Returns
        -------
        dict[str, np.ndarray]
            One noise array per variable.
        """
        x1, x2 = np.asarray(obs["x1"], float), np.asarray(obs["x2"], float)
        x3, x4 = np.asarray(obs["x3"], float), np.asarray(obs["x4"], float)
        return {
            "x1": x1,
            "x2": x2,
            "x3": x3 - x1 - 0.5 * x2**3,
            "x4": x4 + x2 - 0.5 * x1**2,
        }

    def true_counterfactual(
        self, obs: dict[str, float], do: dict[str, float]
    ) -> dict[str, float]:
        """Give the analytic counterfactual of one observation under ``do``.

        Parameters
        ----------
        obs : dict[str, float]
            The factual observation, values of ``x1`` to ``x4``.
        do : dict[str, float]
            Hard interventions ``{node: value}``.

        Returns
        -------
        dict[str, float]
            The counterfactual values of every variable.
        """
        eps = self.abduct_noise({k: np.atleast_1d(v) for k, v in obs.items()})
        cf = self.simulate(do=do, latents=eps)
        return {k: float(cf[k].iloc[0]) for k in cf}

    def true_cf_curves(self) -> dict:
        """Compute the two analytic counterfactual curves of paper Fig. 6.

        Returns
        -------
        dict
            The observation, the intervention grid, and the counterfactual
            values of x3 under do(x2) and of x4 under do(x1).
        """
        x3_cf = [self.true_counterfactual(X_OBS, {"x2": a})["x3"] for a in ALPHA_GRID]
        x4_cf = [self.true_counterfactual(X_OBS, {"x1": a})["x4"] for a in ALPHA_GRID]
        return {
            "x_obs": dict(X_OBS),
            "alphas": [float(a) for a in ALPHA_GRID],
            "x3_cf_do_x2": x3_cf,
            "x4_cf_do_x1": x4_cf,
        }


# %% main ------------------------------------------------------------------------------
if __name__ == "__main__":
    main()
