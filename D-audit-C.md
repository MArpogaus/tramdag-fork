# Audit C: fitting.py, readouts.py, scores.py, plots.py

Repo tramdag, branch cloud/source-nodes, HEAD c602351. Read-only; probes ran
with `.venv/bin/python -I /tmp/probeC.py`.

Effects: 24 pure, 9 api, 0 numerics. Ranked by value, best first.
"cross" marks a cross-module refactor.

## C1 fitting.py:188-198, 781-801, 820-836; callbacks.py:24-39; plots.py:779-781; nodes.py:354 (cross, api)

History carries `val_epoch` so that a mix of validated and unvalidated fits
lines up, and every key except `train` appears lazily via `setdefault`/`.get`:

```python
nd.history.setdefault("val", []).append(val[nd.name])
nd.history.setdefault("val_epoch", []).append(len(nd.history["train"]))
...
val = dict(zip(h.get("val_epoch", []), h.get("val", []), strict=True))
```

Five places (record, `history`, `history_frame`, `_sum_validation_nll`,
`plot_training`) carry this rare-case mechanism. Rewrite: `Node.__init__` sets
`history = {"train": [], "val": [], "lr": []}`; `_record_history` appends
`math.nan` to `val` in an unvalidated epoch, so `val` is aligned with `train`.
Then `val_epoch` goes; `history_frame` uses `h["val"]` directly;
`_sum_validation_nll` checks `math.isnan(nd.history["val"][-1])`;
`plot_training` plots the NaN gap natively; `flow.history` drops its
`val_epoch` branch. Tests `test_plots.py:148` and `test_fit_hooks.py:554-567,
646` read `val_epoch` and need a change (ask first).

## C2 scores.py:60-259 and flow.py:758-788 (cross, api)

Two spellings of one feature: public functions `node_scores` /
`effect_modifier_scan` plus flow methods that only forward, with the full
signature copied and `@torch.no_grad` applied twice:

```python
@torch.no_grad()
def scores(self, df, node):
    return scores.node_scores(self, df, node)
```

The other read-outs (`readouts.py`) are methods with no function twin, so
there are two patterns for one thing. Rewrite: move the bodies of `scores`
and `effect_modifier_scan` into `ReadoutsMixin` (they are read-outs of a
fitted flow); `scores.py` keeps `_compute_dl_ds`, `_list_default_candidates`,
`sup_bb_pvalue`, `CRIT_5PCT`. Drops the public `tramdag.scores.node_scores`
and `tramdag.scores.effect_modifier_scan` (docs/scores.md:143-144,
docs/architecture.md:26 link them). Tests use the method form only.

## C3 fitting.py:1010-1018 (pure for seeded fits)

```python
later = [n for n in self.order if self.nodes[n]._list_side_columns()]
if validation_data is None:
    later = []
```

The docstring says "the nodes with a centered VC fit last", but the base
`TermModule._list_side_columns` returns the sources (`modules.py:264-271`), so
every source-reading node also goes to the second pass and its source column
round-trips through float tensors in `_assign_live_side`. Probe: spec
`{"c": source, "x", "y": CS("x","c", net=...)}` gives `later == ['y']`.
Rewrite: select the nodes whose side columns are not all sources, as one
expression:

```python
later = [] if validation_data is None else [
    n for n in self.order
    if set(self.nodes[n]._list_side_columns()) - set(self.nodes[n].context)
]
```

Seeded fits key each node's stream by name, so results stay identical; an
unseeded fit changes its draw order. `_assign_live_side` (1053) reads as
"assign", but it returns a copy; `_replace_side_columns` says what it does.

## C4 plots.py:592-601, 218-275, 379-395 (pure)

Modifier arrows inject edge midpoints into the node-position dict under
nested tuple keys, and every geometry helper looks endpoints up by key:

```python
pos_all = pos | {(mod, t_edge): tuple(_trace_arc(pos, t_edge, bulges[t_edge], [0.5])[0]) ...}
mod_bulges = {(mod, (mod, t_edge)): _find_clear_bulge(spec, pos_all, (mod, (mod, t_edge)), 0.0, scale) ...}
```

This forces `if n in spec` in `_detect_hit` (a filter for the fake keys) and
the `edge[:2]` skip trick. Rewrite: `_trace_arc(p0, p1, bulge, t)` and
`_find_clear_bulge(spec, pos, p0, p1, bulge, scale, skip)` take points;
modifiers become `(mod, mid, bulge)` triples with
`mid = _trace_arc(pos[a], pos[b], bulges[t_edge], [0.5])[0]`; `_compute_limits`
takes the list of arcs `(p0, p1, bulge)`. Same figure.

## C5 fitting.py:388-771, 224, 405; nodes.py:27, 267 (cross, api: drops `NodeFitMixin`)

`NodeFitMixin` has one user, `Node`, and holds non-fit node methods
(`row_log_prob`, `nll`, `_list_side_columns`, `_check_side_columns`,
`_recenter`). Its circular dependency shows in two function-level imports:

```python
from .nodes import seeded          # in _train_loop
from .nodes import check_columns   # in _check_side_columns
```

Rewrite: move the methods into `Node` (nodes.py grows from 670 to about 1060
lines, under the 1250 cap); fitting.py keeps the loop helpers and `FitMixin`.
Let the two callers wrap `with seeded(seed, stream): _train_loop(...)`, so
fitting.py imports nothing from nodes. `FitMixin` and `ReadoutsMixin` stay:
merged, flow.py would pass 1250 lines. `NodeFitMixin` leaves `__all__` and
docs/code-map.md.

## C6 fitting.py:391-417; modules.py:273-274, 737 (cross, pure)

The generic side-column check hard-codes the centered-VC error text and walks
the modules twice (once in the loop, again in `return self._list_side_columns()`):

```python
raise ValueError(
    f"the centered VC on node {self.name!r} needs its "
    f"propensity column {col!r} in the training frame; ..."
```

The text is true only because `check_columns(train_df, self.context)` already
raised for a missing source. Rewrite: `_check_column(node_name, col, frame)`
in `TermModule` raises the generic `KeyError` for a missing column (`check_columns`);
`VaryingCoefficientModule._check_column` keeps the propensity message and the
range check. `_check_side_columns` collects `cols` in its one loop and
returns `list(dict.fromkeys(cols))`.

## C7 fitting.py:87-105, 377-385, 991-992 (api)

`callbacks=` takes a `Callback`, a bare callable, a list, an iterator, or
(flow) a dict. It needs `_FnCallback`, a double normalization "so an
iterator survives a single pass", and a `getattr` fallback:

```python
restoring = [type(cb).__name__ for cb in out if getattr(cb, "restore_best", False)]
```

Rewrite: `callbacks: list[Callback] = ()` (the flow keeps the per-node dict,
which experiments/helpers.py:115 uses). `_normalize_callbacks` and `_FnCallback`
go. Drop the two-restorers check, which covers a rare case. A
`Callback` subclass replaces a lambda (notebooks/training_strategies.py:287,
tests/test_fit_hooks.py:91, 104, 412 change).

## C8 readouts.py:87-106, 144-146; plots.py:845-851 (cross, pure)

`_find_vc_term` returns a tuple `(nd, t, mods)` built from a dict
`{m.key: m.mods}`. The caller then looks the module up again
(`vc = nd.shifts[t]`). plots.py calls the private method, and
`varying_coefficients` repeats the lookup. Rewrite:
`_find_vc_module(node, t) -> VaryingCoefficientModule`, built over
`vcs = {m.key: m for m in nd.shifts.values() if isinstance(m, VaryingCoefficientModule)}`.
Callers read `vc.key`, `vc.mods`.

## C9 fitting.py:690-741 (pure)

`fit_classical` is a 50-line `try` block that sets `stop_reason` and then
branches on it at once:

```python
else:
    stop_reason = "tolerance"
if stop_reason == "tolerance":
```

Rewrite: extract `_run_lbfgs(node, values, max_iter, history_size) -> (n_iter, stop_reason)`
and fold the polish into the `else` arm:

```python
if n_iter >= max_iter: stop_reason, decrement = "max_iter", _compute_newton_step(...)[1]
elif ...max_eval...: stop_reason, decrement = "max_eval", ...
else:
    decrement, steps, settled = _polish_with_newton(...)
    n_iter += steps
    stop_reason = "tolerance" if settled else "max_iter"
```

## C10 plots.py:588, 615, 191 (pure)

`font_scale` means two things. `scale = st["font_scale"]` is the layout
scale. For given axes, `st["font_scale"]` is then overwritten with the font
size factor, and `_draw_node` reads both (`scale` for geometry, `fs` for
text). Rewrite: leave `st` untouched and pass an explicit `text_scale`
(`scale` for a new figure, `scale * per_unit / INCH_PER_UNIT` for given axes)
to the draw helpers.

## C11 fitting.py:201-228 (api: progress text)

`_train_loop` takes `target`, `label` and `nodes`. The stream key comes from
an identity trick:

```python
stream = f"fit/{label}" if target is nodes[0] else "fit/joint"
```

Rewrite: `fit_jointly` passes `label="joint"`, and the stream is always
`f"fit/{label}"`. The stream keys stay the same, so the numerics do not
change. The verbose line then reads `joint:` instead of `flow:`. With C5, the
caller holds the `seeded` block and this line goes.

## C12 fitting.py:1152 (pure)

`fit_jointly` validates with `self.nll(validation_data)`, which tensorizes
the whole frame again in every epoch. Rewrite: `val_values =
self._tensorize(validation_data)` once, and the closure gives
`{k: float(-v.mean()) for k, v in self._compute_node_log_prob(val_values).items()}`
under `torch.no_grad()`. The live propensity is still recomputed every epoch.

## C13 fitting.py:315-328 (pure; KeyError text)

`_pick_node_value(arg, value, name)` special-cases one argument by its name
string:

```python
if arg == "epochs":
    raise KeyError(f"epochs= has no entry for node {name!r}") from None
```

Rewrite: `_build_node_jobs` resolves `epochs` on its own
(`epochs[name] if isinstance(epochs, dict) else epochs`). The helper becomes
`_pick_node_value(value, name)`, which gives `None` for a missing key. Keep
the `try`/`except KeyError`, so a `defaultdict` still works.

## C14 readouts.py:238-265 (pure; api for "parents")

`groups` is rebound to a new meaning, and the baseline is accumulated by hand
with `keepdim` + `ravel`:

```python
baseline = mean if baseline is None else baseline + mean
```

Rewrite:

```python
groups = [(*grp, *context) for grp in nd.intercept.groups]
means = [raw.mean(dim=0) for raw in raws]
return {"baseline": sum(means).cpu().numpy(),
        "contributions": {"+".join(g): (r - m).cpu().numpy() for g, r, m in zip(groups, raws, means, strict=True)},
        "parents": {"+".join(g): g for g in groups}}
```

The result is bit-identical: `0 + m1` is exact. The `"parents"` key only
splits the label again. Dropping it is api, and 3 tests read it.

## C15 plots.py:91-99, 173 (pure; figure)

`_measure_node_width(name, node | None, scale)`: `None` acts as a flag for
"no kind label". The flag is used only when the node is drawn. Layout, hit
tests and limits always measure with the label, so with `node_kind=False` the
drawn box is narrower than the box the layout avoids. Rewrite: always measure
with the node and drop the `None` path. With `node_kind=False`, a box whose
kind label is the wider text gets a bit wider.

## C16 plots.py:290-306, 330-347 (pure)

`_draw_edge` and `_draw_modifier` each build the same `FancyArrowPatch`
(`connectionstyle=f"arc3,rad={-2 * bulge / dist}"`, `shrinkA=2`,
`**style`). Only the head size, `shrinkB` and `patchB` differ. Rewrite: one
`_add_arc_arrow(ax, p0, p1, bulge, style, patchA, patchB=None, head=(6, 3), shrinkB=2)`.

## C17 fitting.py:654-688 (pure, docs)

The `fit_classical` Notes give background: why Bernstein converges linearly,
spline kinks, eigenvalue floor and ordinal one-hot, and comparing contrasts
with other software. docs/fitting.md does not hold this. Move it there and
keep in the docstring only what the code does (stop reasons, `DECREMENT_TOL`,
float64 round trip). Node.fit Notes (538-546) are borderline. Keep them.

## C18 plots.py:855-858 (pure)

`plot_varying_coefficients` builds median rows for every node in `df`, but
`varying_coefficients` reads only the modifiers. Rewrite:
`rows = pd.DataFrame({m: np.full(len(grid), df[m].quantile(0.5, interpolation="nearest")) for m in vc.mods})`.

## C19 fitting.py:367-373, 781-801 (api)

There are two views of one history: `flow.history` (padded with the last
entry, NaN-filled, `val_epoch` taken from the longest node) and
`history_frame()`. `_pad_with_last` exists only for the first. Option: drop
the property; `plot_training` sums `history_frame()` per epoch after a
per-node `ffill`. Notebook `training_strategies.py:93-108` and about 10 tests
read `flow.history`. Lower value than C1. Decide after C1.

## C20 plots.py:517, 356 (api)

`modifiers: str = "edge"` is a two-value mode switch that is never checked.
Any other string, a typo too, silently gives the `"node"` mode. Rewrite:
`modifiers_on_edge: bool = True`. If the name must stay, check the value.

## C21 plots.py:584 (api)

`spec = getattr(spec_or_flow, "spec", spec_or_flow)` is a duck-typing
fallback. Rewrite: `plot_dag(spec, ...)`, and callers pass `flow.spec`. The
other plots take the flow. Low gain. Take it only if the API is cut anyway.

## C22 plots.py:771-772 (api; test)

```python
if not isinstance(stops, bool):
    raise TypeError(f"stops must be a bool, got {stops!r}")
```

This hand-made type check guards a rare misuse, and it reads like a guard
left over from an old signature. Drop it. `tests/test_plots.py:118` asserts it,
so ask first.

## C23 scores.py:215-236 (pure)

The column choice has a four-part condition where the column test implies
the first part:

```python
elif (t in flow.spec and flow.spec[t].kind == "ordinal" and flow.spec[t].levels == 2
      and f"{t}[1]" in psi_df.columns):
```

Rewrite: `elif f"{t}[1]" in psi_df.columns and f"{t}[2]" not in psi_df.columns:`.
A `[1]` column exists only for an ordinal LS parent, and a missing `[2]`
column means it is binary.

## C24 scores.py:245-259 (pure; api if the column goes)

A dict of row dicts goes through `from_dict` with a constant `crit_5pct`
column in every row. Rewrite:

```python
stat = pd.Series({c: float(np.abs(np.cumsum(psi[np.argsort(df[c].to_numpy(), kind="stable")]) / (sd * math.sqrt(n))).max()) for c in candidates}, dtype=float)
out = pd.DataFrame({"stat": stat, "p_value": stat.map(sup_bb_pvalue), "crit_5pct": CRIT_5PCT, "flag": stat > CRIT_5PCT})
```

Dropping the constant column (the value is `CRIT_5PCT`) is api.

## C25 fitting.py:113-133, 240-253 (pure)

`_log_epoch` has 7 parameters and one caller, and `any(stops)` is computed
twice. Rewrite: `stop = any([bool(cb.on_epoch_end(...)) for cb in cbs])`.
The list keeps every callback running. Inline the print condition, or pass
`stop` only.

## C26 fitting.py:108-110, 136-140 (pure)

`_read_learning_rates` (one line) and `_list_penalized_modules` (one
comprehension) each have one caller. Inline them in `_train_loop`.

## C27 plots.py:26, 154-164, 350-361 (pure)

`_list_term_edges` is a one-use wrapper over `term.cells()` with the jargon
docstring "the per-term authority". Inline it in `_list_dag_edges`:
`[(p, child, EDGE_LABEL.get(tag, tag), joint) for p, tag, joint in term.cells()]`.

## C28 readouts.py:146 (pure)

`... if mods else {}` guards an empty case that needs no guard. The probe
shows `flow._tensorize(df, [])` gives `{}`, and `_encode_features({})` is `{}`.
Drop the conditional.

## C29 readouts.py:68-84 (pure)

`inputs` is computed before the check that uses it. The code looks up
`nd.shifts[parent]` again although `term` holds it, and it builds `x` in two
statements. Rewrite: `curve = term.shift_value(nd, {parent: x.view(-1, 1)})`,
and build `inputs` inside the `raise`.

## C30 readouts.py:149 (pure)

`@torch.no_grad()` on `ls_coefficients` has no effect:
`Node.ls_coefficients` already detaches. Drop it.

## C31 scores.py:52-56 (pure)

The name `after_t` holds `t` and its descendants. Rename it `descendants`, or
`downstream`.

## C32 plots.py small items (pure)

- 696: `-(-len(flow.order) // ncols)`. Use `math.ceil(len(flow.order) / ncols)`.
- 102-108: a nested conditional expression in `_format_kind_label`. Use an
  if chain.
- 119-141: `scale: float = 1.0` is a default that no caller uses, and
  `depth` and `layers` take two passes. Use one loop:
  `layers[depth[name]].append(name)`.
- 787-791: the tail slice is repeated. Use `tail = c[len(c) // 10:]` once.
- 724, 799: `title=None` with `title or "training"`, but the docstring says
  the default is "training". Make the default `"training"`.

## C33 docstrings with internals or background (pure, docs)

- `sup_bb_pvalue` Notes (scores.py:138-148) argue why 100 terms are needed.
  Move this to docs/scores.md.
- `plot_dag` (plots.py:538-544) documents the layout constants and the
  even/odd bend rule of a private helper. Keep the user-facing part only.

## Checked, no finding

- `_FORK_JOB` global: this is the idiom for a fork pool, and the
  alternatives pickle the flow.
- The double `_calibrate`: node calibration is idempotent through the
  `calibrated` flag, and the flow-level call owns the rollback.
- `shift_curve` with a source: the shift key contains the source, so the
  `parents != (parent,)` check also refuses it (probe: key `x+c`).
- `learning_rate`/`optimizer` exclusivity: the `None` default is what makes
  the clash detectable.
- `FitMixin`, `ReadoutsMixin`: one user each. A merge would push flow.py over
  the 1250-line guard, so keep them.
