# Python style

This page holds the code rules of the repository. Each rule names the guard
that enforces it, or says "review" where only a reader can judge it.
[`CONTRIBUTING.md`](https://github.com/tensorchiefs/tramdag/blob/main/CONTRIBUTING.md)
holds the setup and the reasons behind the tooling.

## Layout

- `src/tramdag/` holds framework code only. Research code lives in
  `experiments/`, examples in `notebooks/`. Guard: review.
- Every module reads in the same order, separated by `# %%` markers padded with
  dashes to column 88. A module carries only the sections it has, and these
  eight are the only section names:

  ```python
  # %% imports ---------------------------------------------------------------------------
  # %% global variables ------------------------------------------------------------------
  # %% private functions -----------------------------------------------------------------
  # %% public functions ------------------------------------------------------------------
  # %% private classes -------------------------------------------------------------------
  # %% public classes --------------------------------------------------------------------
  # %% alias -----------------------------------------------------------------------------
  # %% main ------------------------------------------------------------------------------
  ```

  Notebooks keep their narrative cell structure instead. Guard: the
  `section-markers` hook for the names, review for the order and the width.
- [`module-template.py`](module-template.py) shows a module in this layout:
  the sections, the docstrings, a spec class and its runtime class. A new
  module starts from it. Guard: review.
- Formatting, import order and line length follow ruff. Guard: the `ruff-check`
  and `ruff-format` hooks.

## Naming

- Use the most obvious name, the same in code, docs, plot labels and the
  paper's notation (`docs/notation.md`). Invent no terms. Guard: review.
- One concept has one spelling across the public API. Guard: review.
- A private name starts with an underscore. A module's `__all__` is its
  public API and keeps its names. A helper that another module imports has
  a plain name outside `__all__`. Guard: `filters: public` in `mkdocs.yml`
  for the API pages, review for the rest.
- A function name says what it does: a verb and its object, for example
  `resolve_name` or `_convert_sequences`, not `_wire_class` or `_network`. No
  abbreviations, no names that only say "helper". Guard: review.

## Design

- A term is a `Term` subclass with `name` and `module` as class attributes.
  Its options are the keyword arguments of `__init__`, assigned to `self`.
  Guard: `Term.__init_subclass__` for the class attributes, review for the
  options.
- A source is `SourceNode(load=fn)` with a loader function, not a
  subclass. A loader binds its options with `functools.partial`. Guard:
  review.
- Shared behaviour lives once, in the base class: `Term` for the terms,
  `TermModule` and its subclasses for the modules
  ([architecture.md](architecture.md#the-term-contract)). It is a class
  attribute or a default method, and a subclass overrides only what differs.
  Two subclasses with the same override are a defect: move it to the base.
  Guard: review.
- No registries, no compatibility shims. Guard: review.
- Node-kind behavior lives on the node's spec class: its `encode` and its
  `make_likelihood` ([architecture.md](architecture.md#node-kinds)). `Node`
  holds no kind branch. Guard: review.
- No mechanism for a rare case. Discuss it first. Guard: review.
- Queries take a data frame and give numpy or pandas back. Guard: review.

## Errors

- A wrong argument raises `ValueError`, a wrong type `TypeError`, a missing
  column or an unknown node `KeyError`. Guard: review.
- An error message starts lowercase, shows values as `{name!r}` and has no
  trailing period unless it has several sentences. Guard: the
  `error-message-style` hook for the case and the period of a one-line
  message, review for the rest.
- A message says what is wrong and what to do instead. Guard: review.
- A class or function option that names nothing raises the error of
  [`resolve_name()`][tramdag.utils.resolve_name]. It is an `AttributeError`
  when the module has no such attribute and a `ModuleNotFoundError` when
  there is no such module. No wrapper names the option or lists the
  choices. Guard: review.
- A condition that the caller can recover from warns with `warnings.warn`.
  The `stacklevel` points at the user's call. Guard: review.

## Documentation

- Every public module, class, function and method has a NumPy docstring.
  Guard: ruff `D` with `convention = "numpy"`.
- A docstring documents what the code does. Background and maths go to the
  guides in `docs/`, and each fact has one home. Link it, do not repeat it.
  Guard: review.
- Python files carry no comments. Guard: the `no-python-comments` hook.
- Usage examples live in the notebooks only. Guard: review.
- Prose follows the Vale rules and has at most 80 columns. Guard: the `vale`
  and `pymarkdown` hooks.

## Tests

- `tests/` measures the framework against the inline DGPs of
  `tests/conftest.py`. It never imports `experiments/`. Guard: the
  `tests-do-not-import-experiments` hook.
- Validate a causal feature against known truth, never against "runs". Guard:
  review.
- A fix comes with a test that fails without it. Guard: review.
- Mark a long fit with `pytest.mark.slow`, except the fit that is a feature's
  acceptance measurement. Guard: review.
- Numerics stay bit-identical. Guard: `tests/test_statedict_stability.py` and
  the `replications` pre-push hook.

## Logging

The package does not log. `fit(verbose=N)` prints one progress line every `N`
epochs, and `warnings.warn` reports what the caller must know. Guard: review.

## Dependencies

Prefer the standard library, then torch, numpy, pandas and zuko, which the
package already needs. matplotlib is optional and imported by the first plot
call. A new runtime dependency needs a discussion first. Guard: review of
`pyproject.toml`.

## Size and duplication

- A function stays under the complexity limits of complexipy (15 for
  framework code, 10 for examples and tests) and ruff `C90`. Split a function
  instead of raising a limit. Guard: the `complexipy` hooks.
- No block of eight or more lines repeats across the modules of `src/`,
  `experiments/` and `tools/`, and no module there passes 1250 lines. Factor
  a shared helper instead. Guard: the `pylint-size` hook (pylint
  `duplicate-code` and `too-many-lines`).
- Inside one module, one mechanism has one function. Write the same steps
  (an import by path, a type check, a validation) once and call them; do not
  copy them with small changes. The hook above compares modules only.
  Guard: review.
