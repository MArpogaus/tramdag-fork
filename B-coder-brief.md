# Coder brief (rewrite phase)

Repo /home/marcel/Projekte/tidit/stroke_tram_dag/tramdag, branch
cloud/source-nodes. Work in the main checkout, commit locally, never
push. Nobody else edits the repo while you run.

Read: CLAUDE.md, docs/style-python.md, /home/agent/notes/tramdag-shift/
audit/decisions.md (what to do), the audit report of your phase, and
/home/agent/notes/tramdag-shift/decided.md (older decisions; do not
reopen them).

Goal: clean, pythonic, plain code. The user rejected needless methods,
imprecise names, special cases for one class, presets kept for
arbitrary defaults, hand-made checks that duplicate Python's own errors.
Apply the accepted findings of your phase. While you rewrite a file,
also fix anything else of that kind you see in it, and list it.

Guards, before the first change and after each code commit:
- Record a seeded fingerprint at your start HEAD with the scripts in
  /home/agent/notes/tramdag-shift/clean-review/scratch-fix1/ (check.sh,
  base.pt is outdated: record a fresh base into your scratch folder).
  Every commit stays bit-identical to it, except the findings named as
  numerics changes in decisions.md; for those, show the size of the
  change and that the replications stay within bounds.
- `.venv/bin/python -m pytest -q -m "not slow" -n 16`, and the
  statedict test; `.venv/bin/pre-commit run --all-files`. At the end of
  the phase: the full suite, `.venv/bin/mkdocs build --strict`, and every
  notebook headless (`MPLBACKEND=Agg .venv/bin/python notebooks/X.py`;
  capture `rc=$?` right after each run and grep the log for Traceback).
- A fix of a bug comes with a test that fails without it.

Rules: run code only with .venv/bin/python; never uv sync. Never edit
experiments/data/. No comments in Python files. Docs prose: Simplified
Technical English, at most 25 words per sentence, active voice, 80
columns. Docs stay current (architecture.md, code-map.md, the guides).
One logical change per commit, conventional message, subject at most 68
characters, body wrapped at 72, a `BREAKING CHANGE:` footer for a public
API change. NO AI attribution of any kind (no Co-Authored-By, no
"Generated with", no robot emoji). Stage paths by name. `git status -sb`
before each commit. Keep spec.py, flow.py and every module under 1250
lines.

Scratch folder: /home/agent/notes/tramdag-shift/audit/scratch-<phase>/.

Hand back: the commit list; per finding done/skipped with the reason;
extra fixes; the bit-compare result per commit; test and hook results;
the list of changed or removed tests; anything the user must decide.
