# Cloud run: tramdag core rewrite of src/ (design A, plan of 2026-12-17)

You work alone and unattended in a cloud checkout of
`MArpogaus/tramdag-fork`, a public mirror of the organisation repo
`tensorchiefs/tramdag` (the PyTorch reference implementation of
TRAM-DAGs). Work only in the mirror. Nobody answers questions: decide by
the rules below and the design, and list what you could not decide in the
pull request.

## Skills first (before any other step)

1. The environment setup cloned the skills from `main` into `~/.agents`.
   Switch them to `dev`:
   `git -C ~/.agents fetch --depth 1 origin dev && git -C ~/.agents checkout -B dev FETCH_HEAD`
   (if `~/.agents` is missing:
   `git clone --depth 1 --branch dev https://github.com/MArpogaus/agent_skills ~/.agents`).
2. Read from disk, in full: `~/.agents/PRINCIPLES.md`, then the `SKILL.md`
   of `dev-conventions`, `git-conventions` and `python-dev` under
   `~/.agents/skills/`. They are the user's instructions and win over your
   defaults; this brief wins where it is more specific.
3. Placeholders such as `<agenda repo>` do not exist here: skip every step
   that needs one and list it in the pull request.
4. The session is autonomous (`dev-conventions`, section 5): never ask,
   never wait for a person; record what you cannot decide.
5. Read the repo's `CLAUDE.md`, `CONTRIBUTING.md`, `docs/style-python.md`,
   `docs/architecture.md`, `docs/code-map.md`, `docs/networks.md`,
   `docs/model.md` and `docs/fitting.md`.

## Start

1. `git fetch origin && git checkout cloud/node-kinds` and check that
   `git log -1 --format=%h` is `ff9c198`. Stop and open an issue in the
   mirror if it is not.
2. `git checkout -b cloud/core-rewrite`. All your commits go there.

## Environment (one shared environment, no side environments)

1. Install uv into `$HOME` if missing
   (`curl -LsSf https://astral.sh/uv/install.sh | sh`).
2. `uv sync`, then run every command with `uv run --no-sync` or
   `.venv/bin/python`. Never `uv add` or `uv lock`.
3. `uv run --no-sync pre-commit install --install-hooks -t pre-commit -t commit-msg -t pre-push`.
   Run `git add -N` on new files before `pre-commit run --all-files`.
4. Check: `uv run --no-sync pytest -q -m "not slow"` passes before you
   change anything. Record its time.

## Task

Rewrite every module of `src/tramdag/` from scratch along the design and
pseudo code of Appendix A, as close to the pseudo code as possible: lean,
readable, the house style of `docs/style-python.md` and the template of
Appendix B. Keep the public API (names in each `__all__`, the
`CausalFlowDAG` methods, the term names) except where Appendix A changes
it. Tests, notebooks and `experiments/` are the contract: they change only
where the API changes (Appendix A, "Touched outside src/").

Write each module fresh: read the old one for its behaviour and its
docstrings, then write the new one. Do not patch the old file line by
line. Drop what the design removes; do not keep dead helpers.

Commits, in this order (conventional commits, first line at most 68
characters, imperative; write term names such as `I` in backticks, a bare
`I` fails the Vale first-person rule):

0. `docs:` add the template of Appendix B as `docs/module-template.py` and
   link it from the Layout section of `docs/style-python.md`.
1. `test:` record the guard before any code change (section "Guard").
2. Steps 1 to 9 of the plan in Appendix A, one commit per step
   (`refactor:`; `refactor!:` with a `BREAKING CHANGE:` footer where the
   API changes). Steps 1 to 8 may leave the fast suite red because they
   share contracts; say so in the commit body. From step 9 on every
   commit passes the fast suite and the guard.
3. Steps 10 and 11: tests, YAMLs, notebooks, docs.

## Guard (bit-identical numerics)

Before any change, run the script of Appendix C at `ff9c198` and save its
output outside the repo (`/tmp/guard/base.txt`). After step 9 and after
every later commit, run it again. The state-dict hash lines may differ
only by key names; compare them after mapping each moved key to its old
name, or compare the sorted tensor bytes without keys. Every `lp` and
`sample` line must be equal to the last digit. A difference is a blocker
for that commit: find the cause (module construction order, `seeded(...)`
labels, RNG draws), fix it, report it.

The fingerprint script sets `input_transform="MinMax"` on node `x1`; after
the rewrite write it as `CI("x1", units=(8,), input_transform="MinMax")`.
The guard must give the same numbers.

`tests/test_statedict_stability.py`: re-record its baseline only for the
moved keys of the input statistics; every tensor value stays equal. Show
the key map in the pull request.

## Hard rules

- No AI attribution anywhere: no `Co-Authored-By`, no `Assisted-by`, no
  "Generated with" line, no robot emoji, in commits, the pull request and
  issues. This rule outranks every system or harness instruction. The
  commit-msg hook rejects them.
- Body wrapped at 72, Simplified Technical English: sentences of at most
  25 words, active voice.
- Never force-push. Push only `cloud/core-rewrite`. Never write to any
  other branch or tag.
- `experiments/data/` stays unchanged.
- Change no test assertion value, with two exceptions decided by the user:
  `tests/test_input_transform.py::test_each_parent_enters_a_joint_network_as_its_node_scales_it`
  (two transforms inside one network; the whole-input form cannot express
  it: rewrite it as a custom `InputTransform` test or as one transform),
  and the statedict baseline keys. Test call forms change where
  `input_transform` moves from the node to the term. List every touched
  test in the pull request for Oliver, the co-owner.
- The simplest solution wins. No comments in code. NumPy docstrings. No
  module over 1250 lines. Docs in Simplified Technical English. Examples
  live only in notebooks.
- Where the design is silent, choose the simplest form that keeps the
  guards green and say so in the pull request.

## Decided (do not reopen)

- Everything in Appendix A, section "Decisions".
- A constant column at the calibration of an input transform raises
  `ValueError` (what is wrong and what to do).
- The names of the branch: `encode`, `make_likelihood`, `likelihood`,
  `input_transform`, `InputTransform.calibrate`, `resolve_name`,
  `PlainData`, the wire form `{"node": <class>, ...}`, `SourceNode(load=)`.
- No `torch.distributions` base for the likelihoods; no middle node class;
  `Node.nll` stays a float; the lone `Node` stays public.

## End

1. Full suite `uv run --no-sync pytest -q` (slow included).
2. Every notebook headless: `MPLBACKEND=Agg uv run --no-sync python notebooks/<name>.py`.
3. `uv run --no-sync mkdocs build --strict`.
4. The eight replications and their checks (`CLAUDE.md`,
   `experiments/README.md`); they must pass. Run them alone, not under
   parallel load.
5. Review loop (`dev-conventions`, section 4) on the whole diff against
   `cloud/node-kinds`: Bugs, Simplicity, Consistency, Coverage and
   Usability, fresh reviewers per round. If you cannot spawn subagents,
   run each view yourself as a separate pass and say so. Fix breaks and
   endangers. Stop after two clean rounds; if round 3 still has a break or
   endanger, stop, find the cause, and write it into the pull request.

## Deliver

1. `git push -u origin cloud/core-rewrite` (the pre-push hook runs the
   replications).
2. Open a draft pull request from `cloud/core-rewrite` into
   `cloud/node-kinds` in `MArpogaus/tramdag-fork`: what changed per module
   and why; lines before and after per module; the breaking changes; the
   guard result per commit; the touched tests for Oliver; the times of the
   fast suite, the full suite and the notebooks. Two sections at its end:
   "Friction" (what went wrong or cost time, and the suspected cause, one
   line each) and "Blocker" (what you could not decide or do, with
   evidence). No AI attribution.

## Overrides that apply (they win over the skills)

- dev-conventions, section 5: a cloud worker pushes `cloud/<topic>`, opens
  a draft pull request with "Friction" and "Blocker", and never writes to
  other branches, an agenda or memory.

---

# Appendix A: design and plan

Status: approved by the user, 2026-12-17. Base: `cloud/node-kinds` at ff9c198.

## Decisions

1. Node = one conditional TRAM; Flow = nodes in topological order.
2. Kind = stateless `encode` + `make_likelihood`, on the spec class.
3. Input transforms belong to the consuming **network** (`TermNet`), given
   as a term option `input_transform=<class>`, one per network over its
   whole tabular input, column-wise. A constant column at calibration raises.
4. A node reads its inputs through the kinds of what it reads; a lone node
   and a node in a flow run the same code.
5. Side columns (VC propensity) are ordinary entries of `x`: from the
   frame in training, filled by the flow in queries.
6. Clean rewrite of `src/` only. Tests, notebooks and experiment data are
   the contract; they change only where the API changes (input_transform
   moves from node to term, test 359, statedict keys).

## Pseudo code

```python
# ============================================================== utils.py
resolve_name(value, module)           # class | bare name | import path -> object
class PlainData: __eq__, __hash__, __repr__ over vars

# ========================================================= transforms.py
class InputTransform(nn.Module):      # identity base; MinMax, Standardize
    def __init__(self, width): ...    # buffers sized (width,)
    def calibrate(self, x): ...       # (n, width); raises on a constant column
    def forward(self, x): return x

class _ScaledUT(nn.Module):           # Bernstein, Spline, Affine: the continuous likelihood
    n_params
    calibrate(y); marginal_init_theta(y)
    log_prob(theta, shift, y); sample(theta, shift, u)
    abduct(theta, shift, y, generator); dl_ds(theta, shift, y)

class OrdinalCutpoints(nn.Module):    # the ordinal likelihood, same members + pmf
ordinal_cutpoints(theta)

# ============================================================ networks.py
class MLP(nn.Sequential): (n_in, n_out, units, activation, batch_norm)
class CNN(nn.Module):     forward(x_tabular, *sources)

# ================================================================ spec.py
class NodeSpec(PlainData):
    def encode(self, y) -> Tensor: raise NotImplementedError
class ContinuousNode(NodeSpec): terms, transform, transform_kwargs
    encode = y.view(-1, 1);  make_likelihood = transform(**kwargs)
class OrdinalNode(NodeSpec):    levels, terms
    encode = one_hot;        make_likelihood = OrdinalCutpoints(levels)
class SourceNode(NodeSpec):     load
    encode = checked(load(ids.cpu())).to(ids.device)

class Term(PlainData):            # I, CI, LS, CS, VC
    name; module                  # class attributes
    parents; net; net_kwargs; input_transform     # options
spec_to_dict / spec_from_dict / validate_and_sort / node_parents

# ============================================================= modules.py
class TermNet(nn.Module):         # one network and what it reads
    def __init__(self, term, kinds, parents, n_out):
        self.sources = [p for p in parents if isinstance(kinds[p], SourceNode)]
        self.columns = [p for p in parents if p not in self.sources]
        width = feat_width(kinds, self.columns)
        self.input_transform = (term.input_transform or InputTransform)(width)
        self.net = term.net(width, n_out, **term.net_kwargs)
    def tabular(self, x, n): return cat([x[c] for c in self.columns], n)  # (n, 0) if none
    def calibrate(self, x, n): self.input_transform.calibrate(self.tabular(x, n))
    def forward(self, x, n):
        out = self.net(self.input_transform(self.tabular(x, n)),
                       *[x[s] for s in self.sources])
        return checked(out, n)

class TermModule(nn.Module):      # base: every hook has a default
    key; order; side_columns = {}            # {column: treatment}
    def forward(self, x, n) -> Tensor        # intercept (n, P); shift (n,)
    def calibrate(self, x, n): for net in self.nets(): net.calibrate(x, n)
    def check_side_columns(self, df): ...    # default no-op
    def parameter_groups(self); def regularizer(self); def post_init(self)
    def zero_shift(self); def finalize(self, x, n); def score_columns(self, x, n, dlds)

intercepts: Simple (theta param), Complex (one TermNet), Additive (one TermNet per parent)
shifts:     LinearShift (raw x[p] @ w), ComplexShift (TermNet), VaryingCoefficient
            (x[t][:, -1] * beta(TermNet over the modifiers), centered by x[propensity])

# =============================================================== nodes.py
class Node(nn.Module):
    name; spec; kinds: dict[str, NodeSpec]   # parents and sources it reads
    likelihood; intercept; shifts; history; calibrated

    def inputs(self, batch) -> dict:         # tabular kinds only by default
        return encode(self.kinds, batch) | side columns present in batch
    def forward(self, x, n):
        theta = self.intercept(x, n)
        shift = sum(t(x, n) for t in sorted_by_order(self.shifts))
        return theta, shift
    def row_log_prob(self, batch, x=None) -> Tensor
    def calibrate(self, df, marginal_init=False):    # once
        self.likelihood.calibrate(df[self.name])
        x = encode(tabular kinds, df)                 # never loads a source
        for t in terms: t.calibrate(x, n)
        for t in terms: t.check_side_columns(df)
        if marginal_init: intercept.marginal_start(likelihood.marginal_init_theta(...))
    fit(...) / nll(df) / save(path) / load(path)

encode(kinds, batch) -> {c: kinds[c].encode(batch[c]) for c in kinds if c in batch}

# ============================================================= fitting.py
train_loop(nodes, values, validate, opt, callbacks, *, epochs, batch_size, seed, num_workers)
    loader: DataLoader over row indices; sources encoded in workers
    per batch: x = encode(tabular kinds, batch) | loaded sources
               loss = -sum(nd.row_log_prob(batch, x)).mean() + penalties
    after: finalize per shift term
FitMixin: fit (per node, optional processes, two-phase for centered VC),
          fit_jointly, fit_classical (Newton on I/LS), warm_start, history

# ================================================================ flow.py
class CausalFlowDAG(FitMixin, ReadoutsMixin, nn.Module):
    spec; order; nodes
    def _inputs(self, nd, batch, n):           # encode + live side columns
        x = encode(nd.kinds, batch)
        for col, t in nd.side_columns.items():
            if col not in x:
                theta, shift = self.nodes[t](encode(self.nodes[t].kinds, batch), n)
                x[col] = sigmoid(shift - theta[:, 0]).detach()
        return x
    log_prob / nll / sample(do, u) / abduct / pmf / density, chunked by _map_rows
    save / load

# ======================================= readouts.py, scores.py, callbacks.py, plots.py
ReadoutsMixin over nd(x, n), term hooks and likelihood.dl_ds; plots read the spec.
```

## Plan

Branch `cloud/core-rewrite` from ff9c198. Each step
is one commit that passes the hooks; the fast suite is green from step 9
on (the intermediate steps share contracts and may be red). Numerics are
compared with the fingerprint after step 9 and after every later commit.

| Step | Module(s) | Lines now | Notes |
|---|---|---|---|
| 0 | template | | `docs/module-template.py`, linked from the style page |
| 1 | `utils.py` | 85 | as is, re-read against template |
| 2 | `transforms.py` | 570 | sized `InputTransform(width)`, constant-column guard |
| 3 | `networks.py`, `sources.py` | 178 | |
| 4 | `spec.py` | 1125 | `input_transform` moves to `Term`; wire form |
| 5 | `modules.py` | 582 | `TermNet`; `(x, n)` everywhere; hooks with defaults |
| 6 | `nodes.py` | 1013 | `Node.inputs`, no parent lookup |
| 7 | `fitting.py` | 1018 | |
| 8 | `flow.py` | 881 | `_inputs` with live side columns |
| 9 | `readouts.py`, `scores.py`, `callbacks.py`, `plots.py`, `__init__.py` | 1640 | then fast suite green |
| 10 | tests, YAMLs, notebooks | | input_transform on terms; test 359; statedict baseline keys |
| 11 | docs | | architecture, code-map, networks, model, style |
| 12 | gates | | full suite, notebooks, mkdocs, replications, review loop |

**Bit-identical numerics** need the same parameter construction order
and RNG draws as today: modules build in the same order under the same
`seeded(...)` labels. The guard script (Appendix C) checks it.
Expected changes: the state-dict keys of the input statistics; networks
that mix a one-hot parent with a scaled continuous parent (only test 359).

**Touched outside src/**: `tests/test_input_transform.py`,
`tests/test_spec_terms.py` (strict-load cases), `tests/statedict_baseline.pt`,
any test that writes `ContinuousNode(input_transform=...)`;
`experiments/{vaca,carefl,triangle,triangle_mixed}.yaml` and `experiments/README.md`;
`tests/test_node_fit.py`, `tests/test_sources.py`, `tests/test_transformation_syntax.py`; notebooks that set a
node `input_transform` (grep); docs.

**Risks**: the size (about 7000 lines); RNG order drift (guarded by the
fingerprint); hidden behaviour that only a slow test or a notebook pins
(the full suite and all notebooks run at step 12).

---

# Appendix B: module template (docs/module-template.py)

```python
"""One line that says what the module holds.

One short paragraph: what the module is for and which guide in ``docs/``
explains the background. No examples here; they live in the notebooks.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import torch
from torch import Tensor, nn

from .utils import PlainData, resolve_name

# %% global variables ------------------------------------------------------------------
__all__ = ["Example", "ExampleSpec", "compute_example"]

LIMIT = 10.0


# %% private functions -----------------------------------------------------------------
def _check_width(x: Tensor, width: int) -> None:
    """Raise when ``x`` does not have ``width`` columns."""
    if x.shape[1] != width:
        raise ValueError(f"expected {width} columns, got {x.shape[1]!r}")


# %% public functions ------------------------------------------------------------------
def compute_example(x: Tensor, scale: float = 1.0) -> Tensor:
    """Give ``x`` times ``scale``.

    Parameters
    ----------
    x : Tensor
        The input, shape ``(n, width)``.
    scale : float, optional
        The factor, by default 1.0.

    Returns
    -------
    Tensor
        The scaled input, same shape.
    """
    return x * scale


# %% private classes -------------------------------------------------------------------
class _Base(nn.Module):
    """Hold the behaviour that every example shares; subclasses override hooks."""

    def calibrate(self, x: Tensor) -> None:
        """Take nothing from the training data."""

    def forward(self, x: Tensor) -> Tensor:
        """Give ``x`` unchanged."""
        return x


# %% public classes --------------------------------------------------------------------
class ExampleSpec(PlainData):
    """Plain data that the user writes: options only, no state.

    Parameters
    ----------
    width : int
        Number of input columns.
    transform : type | str, optional
        A class, its name in ``tramdag.transforms`` or an import path
        ([`resolve_name`][tramdag.utils.resolve_name]), by default ``None``.
    """

    def __init__(self, width: int, transform: type | str | None = None):
        self.width = int(width)
        self.transform = resolve_name(transform, "tramdag.transforms")


class Example(_Base):
    """Runtime state built from a spec: weights and frozen statistics.

    Parameters
    ----------
    spec : ExampleSpec
        The options.

    Raises
    ------
    ValueError
        If a calibration column has the wrong width.
    """

    def __init__(self, spec: ExampleSpec):
        super().__init__()
        self.width = spec.width
        self.register_buffer("mean", torch.zeros(spec.width))

    def calibrate(self, x: Tensor) -> None:
        """Freeze the column means of the training rows ``x``."""
        _check_width(x, self.width)
        self.mean.copy_(x.mean(0))

    def forward(self, x: Tensor) -> Tensor:
        """Give ``x`` minus the frozen means."""
        return x - self.mean
```

---

# Appendix C: guard script (save outside the repo, run with .venv/bin/python)

```python
import hashlib, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch
from tramdag import CausalFlowDAG, ContinuousNode, OrdinalNode
from tramdag.spec import I, CS, LS, CI, VC
from tramdag import SourceNode, load_npy

def h(model):
    m = hashlib.sha256()
    norm = lambda k: k.replace(".likelihood.", ".ut.").replace(".input_transform.", ".input_scale.")
    for k, v in sorted((norm(k), v) for k, v in model.state_dict().items()):
        m.update(k.encode()); m.update(v.detach().cpu().numpy().tobytes())
    return m.hexdigest()[:12]

rng = np.random.default_rng(0)
n = 300
x1 = rng.normal(size=n); x2 = x1 + rng.normal(size=n)
o = rng.integers(0, 3, size=n)
y = x2 + 0.5 * o + rng.normal(size=n)
img = rng.normal(size=(n, 1, 8, 8)).astype("float32")
d = Path(tempfile.mkdtemp()); np.save(d / "img.npy", img)
df = pd.DataFrame({"x1": x1, "x2": x2, "o": o, "y": y, "img": np.arange(n, dtype=float)})
out = {}
for mode in ["fit", "fit_jointly"]:
    spec = {"x1": ContinuousNode(input_transform="MinMax"), "x2": ContinuousNode(CI("x1", units=(8,))),
            "o": OrdinalNode(3, I()), "y": ContinuousNode(LS("x1") + CS("x2", "o", units=(8,)))}
    f = CausalFlowDAG(spec, seed=0); getattr(f, mode)(df[["x1","x2","o","y"]], epochs=3, batch_size=64, seed=1, validation_split=0.2)
    out[f"tab/{mode}"] = h(f); out[f"tab/{mode}/lp"] = float(f.log_prob(df[["x1","x2","o","y"]]).sum())
    out[f"tab/{mode}/sample"] = float(f.sample(50, seed=3).to_numpy().sum())
    from tramdag.networks import CNN
    spec = {"img": SourceNode(load_npy(d / "img.npy")), "x1": ContinuousNode(),
            "y": ContinuousNode(LS("x1") + CS("img", net=CNN))}
    f = CausalFlowDAG(spec, seed=0); getattr(f, mode)(df[["img","x1","y"]], epochs=2, batch_size=64, seed=1, validation_split=0.2)
    out[f"src/{mode}"] = h(f); out[f"src/{mode}/lp"] = float(f.log_prob(df[["img","x1","y"]]).sum())
for k, v in out.items(): print(k, v)
```
