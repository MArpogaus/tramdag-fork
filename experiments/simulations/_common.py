"""Helpers shared by the SCM generators.

Each generator owns its structural equations; what they share is the
boilerplate around them — drawing the standard-logistic latent, resolving
the ``(n, rng, latents)`` triple, and the seed offsets of the named
datasets.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# %% public functions ------------------------------------------------------------------
def sigmoid(x: np.ndarray) -> np.ndarray:
    """Give the logistic function of ``x``."""
    return 1.0 / (1.0 + np.exp(-x))


def clamp(value, n: int) -> np.ndarray:
    """Broadcast a ``do`` value to shape ``(n,)``.

    The value is a scalar or one value per row. A per-row array covers the
    soft intervention ``x1 -> x1 + 1`` of paper appendix C.4. Every generator
    clamps through here, so an intervention behaves the same in all of them.
    """
    return np.broadcast_to(np.asarray(value, dtype=float), (n,)).copy()


def resolve_latents(gen, n, rng, latents) -> tuple[dict[str, np.ndarray], int]:
    """Give the latents to simulate from, and their row count.

    Draws a fresh set from ``gen.draw_latents`` unless ``latents`` is
    given, in which case ``n`` and ``rng`` are ignored.

    Raises
    ------
    ValueError
        If neither ``n`` nor ``latents`` is given.
    """
    if latents is not None:
        return latents, len(next(iter(latents.values())))
    if n is None:
        raise ValueError("provide either n or latents")
    return gen.draw_latents(n, rng or np.random.default_rng(gen.seed)), n


def make_parser(description: str, default_out: Path) -> argparse.ArgumentParser:
    """Build the parser every dataset generator shares.

    ``--out``, ``--seed`` (required), ``--n-obs`` (required) and ``--force``.
    A generator with its own option adds it before ``parse_checked``.
    """
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--out", type=Path, default=default_out)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n-obs", type=int, required=True)
    p.add_argument("--force", action="store_true", help="overwrite an existing folder")
    return p


def parse_checked(p: argparse.ArgumentParser, argv: list[str] | None):
    """Parse ``argv`` and refuse an existing output folder without ``--force``.

    The frozen data is a contract.
    """
    args = p.parse_args(argv)
    if args.out.exists() and not args.force:
        raise SystemExit(
            f"{args.out} exists: the frozen data is a contract. A new seed or new "
            "equations belong in a NEW folder (--out); pass --force to overwrite."
        )
    return args


def parse_args(description: str, default_out: Path, argv: list[str] | None):
    """Parse the command line every dataset generator shares."""
    return parse_checked(make_parser(description, default_out), argv)


def write_dataset(out: Path, obs: pd.DataFrame, truth: dict) -> None:
    """Write ``obs.csv`` and ``truth.json`` into ``out``, creating it."""
    out.mkdir(parents=True, exist_ok=True)
    obs.to_csv(out / "obs.csv", index=False)
    (out / "truth.json").write_text(json.dumps(truth, indent=2) + "\n")


# %% public classes --------------------------------------------------------------------
class DatasetDraws:
    """The named dataset draws every generator shares.

    Each generator owns ``simulate`` and ``draw_latents``; the draws below
    only pick the random stream. The seed offsets are part of the frozen
    data contract in ``data/``, so they live here once: observational
    ``+1``, interventional ``+501``, counterfactual ``+2``.
    """

    def simulate(
        self,
        n: int | None = None,
        *,
        rng: np.random.Generator | None = None,
        do: dict[str, float] | None = None,
        latents: dict[str, np.ndarray] | None = None,
    ) -> pd.DataFrame:
        """Forward-sample the SCM.

        Parameters
        ----------
        n : int | None, optional
            Number of rows. Required unless ``latents`` is given.
        rng : np.random.Generator | None, optional
            Random source. Defaults to a generator seeded with
            ``self.seed``.
        do : dict[str, float] | None, optional
            Hard interventions ``{node: value}``. A per-row array is also
            accepted, for the soft intervention of paper appendix C.4.
        latents : dict[str, np.ndarray] | None, optional
            Reuse a fixed latent draw. If given, ``n`` and ``rng`` are
            ignored.

        Returns
        -------
        pd.DataFrame
            The sample, one column per variable.

        Raises
        ------
        ValueError
            If both ``n`` and ``latents`` are omitted.
        """
        raise NotImplementedError

    def observational(self, n: int, seed_offset: int = 0) -> pd.DataFrame:
        """Draw an observational sample of ``n`` rows."""
        rng = np.random.default_rng(self.seed + 1 + seed_offset)
        return self.simulate(n, rng=rng)

    def interventional(self, n: int, do: dict[str, float]) -> pd.DataFrame:
        """Draw ``n`` rows from the mutilated SCM — the L2 ground truth."""
        rng = np.random.default_rng(self.seed + 501)
        return self.simulate(n, rng=rng, do=do)

    def counterfactual_pair(
        self, n: int, do: dict[str, float]
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Draw a factual sample and its counterfactual under ``do``.

        Both arms share one latent draw, so the pair gives true individual
        counterfactuals — which real data can never supply. Use it to score
        a flow's abduction.
        """
        rng = np.random.default_rng(self.seed + 2)
        latents = self.draw_latents(n, rng)
        return self.simulate(latents=latents), self.simulate(latents=latents, do=do)
