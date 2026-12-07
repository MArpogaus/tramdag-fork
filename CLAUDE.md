# CLAUDE.md

`tramdag` is the PyTorch reference implementation of TRAM-DAGs (Sick & Dürr,
CLeaR 2025). `README.md` says what it is; this file says how to work in it.

## Commands

```bash
uv sync                                        # install from the pinned uv.lock
uv run pytest -q -m "not slow"                 # fast suite (PR CI)
uv run pytest -q                               # full suite (nightly)
uvx ruff check . && pre-commit run --all-files # the hooks CI enforces
uv run mkdocs build --strict                   # docs; README.md is index.md
MPLBACKEND=Agg uv run python notebooks/<name>.py   # a notebook, headless
cd experiments && uv run python -m triangle atan-cs   # one replication
cd experiments && uv run python -m check triangle-atan-cs  # vs ground truth
```

## Layout

- `src/tramdag/` is framework code only. `spec.py` declares, `modules.py`
  runs, `nodes.py` holds `Node`, which covers both node kinds and fits itself
  through `NodeFitMixin`, `flow.py` composes `FitMixin` and
  `ReadoutsMixin`. `docs/architecture.md` and `docs/code-map.md` are the
  implementation documentation; keep them current.
- `tests/` measures against three inline DGPs in `conftest.py` and never
  imports `experiments/`.
- `experiments/` holds the paper replications and their frozen data; each
  variant's YAML carries the whole model and recipe, the code has no
  defaults. `experiments/data/` is a contract: new seed or equations means a
  new folder.
- `notebooks/*.py` are jupytext sources; git tracks only
  `demo_tram_dag_colab.ipynb`, and you regenerate it from its `.py`.
- `docs/` are the guides: usage and maths background. Each subject has one
  home (`README.md` lists them); link it, do not repeat it. Examples live in
  the notebooks only. Docstrings document functionality and implementation,
  not background. No anecdotes or history anywhere.

## Conventions

- Latent-scale signs: continuous adds the shift, ordinal subtracts it
  (`docs/notation.md`). The ordinal likelihood stays in log space
  (`docs/model.md`). Parents enter raw or one-hot; seeding happens at
  construction (`docs/code-map.md`).
- `docs/style-python.md` holds the code rules (layout, naming, errors, docs,
  tests, size) and the guard of each.
- Commits follow conventional commits; `cz bump` tags the release and
  `cz changelog` writes `CHANGELOG.md`.

## Hard rules

- Never edit `experiments/data/`, test assertion values, or model maths and
  defaults without an explicit request. Numerics stay bit-identical.
- Before adding a mechanism for a rare edge case, discuss it first. The
  simplest solution without special treatment wins.
- Validate a causal feature against known truth, never against "runs".
