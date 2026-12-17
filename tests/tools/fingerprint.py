"""Numerics fingerprint: the bit-identity guard of a refactor of ``src/``.

Fits two small flows, one tabular and one with an image source, with ``fit``
and with ``fit_jointly``. It prints one hash of each state dict, one hash of
its sorted tensor bytes without keys, the summed log-likelihood and, for the
tabular flow, the sum of a seeded sample. ``fingerprint_baseline.txt`` holds
the output at the start of the refactor. Every ``vals``, ``lp`` and
``sample`` line must match it to the last digit. A keyed hash may differ
only where a state-dict key moved.

Usage:  uv run python tests/tools/fingerprint.py > /tmp/fingerprint.txt
"""

# %% imports ---------------------------------------------------------------------------
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from tramdag import (
    CI,
    CS,
    LS,
    CausalFlowDAG,
    ContinuousNode,
    I,
    OrdinalNode,
    SourceNode,
    load_npy,
)
from tramdag.networks import CNN

# %% global variables ------------------------------------------------------------------
TABULAR = ["x1", "x2", "o", "y"]

SOURCE = ["img", "x1", "y"]


# %% private functions -----------------------------------------------------------------
def _rename(key):
    return key.replace(".likelihood.", ".ut.").replace(
        ".input_transform.", ".input_scale."
    )


def _hash_keys(flow):
    m = hashlib.sha256()
    for k, v in sorted((_rename(k), v) for k, v in flow.state_dict().items()):
        m.update(k.encode())
        m.update(v.detach().cpu().numpy().tobytes())
    return m.hexdigest()[:12]


def _hash_values(flow):
    m = hashlib.sha256()
    for b in sorted(
        v.detach().cpu().numpy().tobytes() for v in flow.state_dict().values()
    ):
        m.update(b)
    return m.hexdigest()[:12]


def _frame(n=300):
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=n)
    x2 = x1 + rng.normal(size=n)
    o = rng.integers(0, 3, size=n)
    y = x2 + 0.5 * o + rng.normal(size=n)
    img = rng.normal(size=(n, 1, 8, 8)).astype("float32")
    folder = Path(tempfile.mkdtemp())
    np.save(folder / "img.npy", img)
    frame = pd.DataFrame(
        {"x1": x1, "x2": x2, "o": o, "y": y, "img": np.arange(n, dtype=float)}
    )
    return frame, folder / "img.npy"


def _tabular_spec():
    return {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(CI("x1", units=(8,), input_transform="MinMax")),
        "o": OrdinalNode(3, I()),
        "y": ContinuousNode(LS("x1") + CS("x2", "o", units=(8,))),
    }


def _source_spec(path):
    return {
        "img": SourceNode(load_npy(path)),
        "x1": ContinuousNode(),
        "y": ContinuousNode(LS("x1") + CS("img", net=CNN)),
    }


def _record(out, label, flow, df):
    out[label] = _hash_keys(flow)
    out[f"{label}/vals"] = _hash_values(flow)
    out[f"{label}/lp"] = float(flow.log_prob(df).sum())


# %% public functions ------------------------------------------------------------------
def fingerprint():
    df, path = _frame()
    out = {}
    for mode in ["fit", "fit_jointly"]:
        flow = CausalFlowDAG(_tabular_spec(), seed=0)
        getattr(flow, mode)(
            df[TABULAR], epochs=3, batch_size=64, seed=1, validation_split=0.2
        )
        _record(out, f"tab/{mode}", flow, df[TABULAR])
        out[f"tab/{mode}/sample"] = float(flow.sample(50, seed=3).to_numpy().sum())
        flow = CausalFlowDAG(_source_spec(path), seed=0)
        getattr(flow, mode)(
            df[SOURCE], epochs=2, batch_size=64, seed=1, validation_split=0.2
        )
        _record(out, f"src/{mode}", flow, df[SOURCE])
    return out


def main():
    for k, v in fingerprint().items():
        print(k, v)
    return 0


# %% main ------------------------------------------------------------------------------
if __name__ == "__main__":
    sys.exit(main())
