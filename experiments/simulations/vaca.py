"""The VACA / CNF benchmark DGP (Sick & Dürr, 2025, App. C.1).

Originally from Sánchez-Martín et al. (2022, App. E.1), used in the paper to
benchmark TRAM-DAG against Causal Normalizing Flows on L1
(observational fit, Fig. 4) and L2 (interventional distributions, Fig. 5):

```
x1 ~ 0.5 N(-2, 1.5) + 0.5 N(1.5, 1)        (bimodal; sd of the 1st comp. is
                                             sqrt(1.5) — the paper's headline
                                             L1 case that the default CNF
                                             fails to fit)
x2 = -x1 + N(0, 1)
x3 =  x1 + 0.25 x2 + N(0, 1)
```

Gaussian noise, so this DGP is deliberately *outside* the flow's logistic-latent
family — a flexible (all-``ci``) TRAM-DAG still has to fit it. Interventional
queries: the paper's text says a in {-3, -2, 0}, but its Fig. 5 and the R
code use {-3, -1, 0} — the grid this repo follows (docs/paper-replication.md).

CLI:

```
uv run python -m simulations.vaca --out data/vaca --seed 42 \
    --n-obs 5000 --mc-n 1000000
```
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import (
    DatasetDraws,
    clamp,
    make_parser,
    parse_checked,
    resolve_latents,
    write_dataset,
)

# %% global variables ------------------------------------------------------------------
DO_X2_VALUES = (-3.0, -1.0, 0.0)


# %% public functions ------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    """Regenerate the frozen CSV files of this data-generating process."""
    p = make_parser("Generate the VACA benchmark data.", Path("data/vaca"))
    p.add_argument("--mc-n", type=int, required=True)
    args = parse_checked(p, argv)
    gen = VacaTriangle(seed=args.seed)
    obs = gen.observational(args.n_obs)

    truth = {
        "source": "arXiv:2503.16206 App. C.1 (orig. Sanchez-Martin 2022 E.1)",
        "seed": args.seed,
        "n_obs": args.n_obs,
        "scm": {
            "x1": "0.5 N(-2,1.5) + 0.5 N(1.5,1)",
            "x2": "-x1 + N(0,1)",
            "x3": "x1 + 0.25*x2 + N(0,1)",
        },
        **gen.true_moments(args.mc_n),
    }
    write_dataset(args.out, obs, truth)
    print(
        f"[vaca] n={len(obs)}  x1 bimodal: mean={obs['x1'].mean():+.3f} "
        f"std={obs['x1'].std():.3f}"
    )


# %% public classes --------------------------------------------------------------------
@dataclass
class VacaTriangle(DatasetDraws):
    """SCM generator for the VACA bimodal triangle."""

    seed: int

    def draw_latents(self, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Draw the latent noise of every variable, ``n`` rows each."""
        return {
            "x1_mix": rng.uniform(size=n),
            "x1_a": rng.normal(size=n),
            "x1_b": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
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
            first_component = -2.0 + np.sqrt(1.5) * latents["x1_a"]
            second_component = 1.5 + 1.0 * latents["x1_b"]
            x1 = np.where(latents["x1_mix"] < 0.5, first_component, second_component)

        if "x2" in do:
            x2 = clamp(do["x2"], n)
        else:
            x2 = -x1 + latents["x2"]

        if "x3" in do:
            x3 = clamp(do["x3"], n)
        else:
            x3 = x1 + 0.25 * x2 + latents["x3"]

        return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})

    def true_moments(self, mc_n: int) -> dict:
        """Give the observational and interventional ground-truth moments.

        Under ``do(x2=a)``: ``x3 = x1 + 0.25 a + N(0,1)``, so
        ``E = E[x1] + 0.25 a`` and ``Var = Var[x1] + 1``. These and the sd
        of the bimodal source are exact. Monte Carlo values for the
        observational moments are stored too, with the same estimator a
        test uses — unless ``mc_n`` is 0, which skips the draw.

        Parameters
        ----------
        mc_n : int, optional
            Monte Carlo sample size; 0 for analytic only.

        Returns
        -------
        dict
            ``std_x1_analytic``, the analytic x3 moments per ``do(x2)`` value
            and, for ``mc_n > 0``, ``mc_n`` with the observational
            ``obs_mean`` and ``obs_std`` per column.
        """
        mu1 = 0.5 * (-2.0) + 0.5 * 1.5
        var1 = 0.5 * (1.5 + (-2.0 - mu1) ** 2) + 0.5 * (1.0 + (1.5 - mu1) ** 2)
        out = {
            "std_x1_analytic": float(np.sqrt(var1)),
            "do_x2": {
                str(a): {
                    "mean_x3_analytic": mu1 + 0.25 * a,
                    "std_x3_analytic": float(np.sqrt(var1 + 1.0)),
                }
                for a in DO_X2_VALUES
            },
        }
        if mc_n:
            obs = self.observational(mc_n, seed_offset=777)
            out["mc_n"] = mc_n
            out["obs_mean"] = {c: float(obs[c].mean()) for c in obs}
            out["obs_std"] = {c: float(obs[c].std()) for c in obs}
        return out


# %% main ------------------------------------------------------------------------------
if __name__ == "__main__":
    main()
