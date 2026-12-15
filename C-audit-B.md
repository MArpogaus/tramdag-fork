# Audit B: modules.py, nodes.py, flow.py, callbacks.py

Repo HEAD c602351 (branch cloud/source-nodes), read-only. Line numbers are
at that commit. Effects: pure = bit-identical, no public API change;
api = public name, signature, contract or checkpoint keys change;
numerics = results change. "x-module" = the rewrite touches modules
outside this audit's four.

Counts: 26 findings. pure 13, api 10, numerics 3.

Ranked by value, highest first.

---

## B1. Sources ride the callable input-transform path; the checkpoint stores every training ID (api, x-module)

flow.py:67, 94-112; modules.py:113-172, 234

```python
def _load_source(name: str, source: SourceNode, x: Tensor, train: Tensor) -> Tensor:
    """Give ``source.load(x)`` for the source ``name``; ``train`` is unused.
...
out.input_transform = column_transforms(term.input_transform, out.parents, {}) | {
    s: partial(_load_source, s, sources[s]) for s in read
}
```

The source `load` is disguised as a user callable `fn(x, train)`. So
`_InputTransform` treats the source column as `"callable"` and
`calibrate` freezes the raw training IDs as a `train_cols` buffer. Probe
(`CS("c", net=_CtxLinear)`, 300 training rows, after `fit`):
`{'nodes.y.shifts.c._input_transform.train_cols': (300, 1)}`. That state
is never read; it bloats every checkpoint and every `state_dict()` copy
(`EarlyStopping` deep-copies it each improving epoch). The disguise also
forces the dead `train` parameter, the `partial`, and the re-encoding of the
plain `input_transform` into a mapping with an empty schema
(`column_transforms(..., {})`) in `_resolve_source_parents`.

Rewrite: the term copy carries the sources themselves, the module calls
them directly, and `_InputTransform` sees only the parents.

```python
# flow.py
out = copy.copy(term)
out.parents = tuple(p for p in term.parents if p not in sources)
out.context = {s: sources[s] for s in read}          # name -> SourceNode

# modules.py (TermModule._attach_inputs / _gather_inputs)
self.context = tuple(term.context)
self._sources = dict(term.context)                    # plain dict, no state
...
return x, [_load_source(c, self._sources[c], feats[c].view(-1, 1)) for c in self.context]
```

`_load_source` moves to modules.py without `train`. Numerics identical
(same calls on the same tensors); checkpoints lose the `train_cols` keys of
source columns, so old checkpoints of source flows need `strict` handling or
a re-save (pre-1.0: accept the break).

## B2. Every hook takes a `node` argument that no implementation reads (api, x-module)

modules.py:307, 328, 376, 379, 412, 455, 490, 494, 586, 697, 720

```python
def shift_value(self, node: Node, feats: dict) -> Tensor:
def theta_value(self, node: Node, feats: dict, n: int) -> Tensor:
def split_theta(self, node: Node, feats: dict, n: int) -> list[Tensor]:
def finalize(self, node: Node, feats: dict) -> None:
```

No shipped module and no custom module in `tests/` (test_custom_terms.py:157,
206, 228, 246; test_sources.py:621) uses `node`. Only
`LinearShiftModule.score_columns` reads `node.schema[parent]`, which the
module can keep at construction as `VaryingCoefficientModule` already does
with `t_is_ord`. Drop `node` from `shift_value`, `theta_value`,
`split_theta`, `finalize` and `score_columns`; LS stores
`self.ordinal = schema[parent] != "continuous"`. Callers: nodes.py:531, 534;
readouts.py:139, 249; fitting.py:604; scores.py:121; docs/architecture.md:
102, 113. The `TYPE_CHECKING` import of `Node` in modules.py then goes.

## B3. Two entry points per module: `forward` and the `*_value` hook (api, x-module)

modules.py:408-414, 451-458, 530-540, 578-589, 642-648, 697-699

```python
def forward(self, x: Tensor, *context: Tensor) -> Tensor:
    return run_network(self.net, self.key, 1, x, *context).squeeze(-1)
...
def shift_value(self, node: Node, feats: dict) -> Tensor:
    x, context = self._gather_inputs(feats, self.parents)
    return self(x, *context)
```

Each `forward` exists only to be called by its own hook one line below (only
tests call `cs(x)` directly, test_flow.py:274). Make the hook the
`forward`: `ShiftModule.forward(feats)` and `InterceptModule.forward(feats,
n)`; `Node.theta_shift` calls `self.intercept(feats, n)` and `m(feats)`.
`VC.forward(t, mod_feats)` folds into `forward(feats)`; `beta` stays for the
read-out. Removes six methods; numerics identical. Do together with B2.

## B4. `calibrate_intercept` sets the node's transform domain inside the intercept module (api, x-module)

modules.py:353-373; nodes.py:456-458

```python
def calibrate_intercept(self, train_df: pd.DataFrame, own, ut) -> None:
    """...The intercept slot calibrates one thing more than every other term, so
    it says so in its own name rather than widening ``calibrate``: ...
    self.calibrate(train_df)
    if ut is None:
        return
    q = own.quantile([ut.range_q, 1.0 - ut.range_q])
```

The monotone transform `ut` belongs to the `Node`; the intercept module
only passes it through. Move the quantile check and `set_range` into
`Node._calibrate` (or a `_ScaledUT` method that takes the column), and
calibrate all terms in one loop:

```python
for m in self._list_term_modules():
    m.calibrate(train_df)
if self.ut is not None:
    self.ut.set_range_from(train_df[self.name])   # quantiles + spread check
```

Pure numerically (no RNG, independent state); `calibrate_intercept` leaves
the public contract (architecture.md:108).

## B5. Calibration freezes statistics in float32 even in a float64 model (numerics, bug)

modules.py:255-262, 162

```python
torch.as_tensor(train_df[p].to_numpy(dtype=np.float32).copy())
...
self._buffers["train_cols"] = block.detach().to(self.train_cols.device)
```

Probe with `flow.double()`: `standardize` mean `1.3334622383117676` against
the float64 column mean `1.3334623298042296`; a callable's `train_cols`
stays `torch.float32`. Everything else (`tensorize`) uses the model dtype.
Rewrite with the dtype and device of the transform's own buffers, one
expression instead of a per-column stack:

```python
buf = next(tr.buffers())
cols = torch.tensor(train_df[list(tr.cols)].to_numpy(), dtype=buf.dtype, device=buf.device)
```

Bit-identical for float32 models (one float64-to-float32 rounding either
way); changes results only for float64 models, which is the fix. Needs a
test that fails without it.

## B6. `read_checkpoint` takes a build callback and `load_weights` patches buffers from outside (pure)

nodes.py:213-245, 663-670; flow.py:829-837

```python
def read_checkpoint(path, device, build: Callable[[dict], nn.Module]):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    with torch.random.fork_rng(devices=[]):
        model = build(ckpt)
    load_weights(model, ckpt["state_dict"])
```

The callback plus `fork_rng` exist so construction leaves the global RNG
alone; the constructors already do that with `seed=` (`seeded` forks the
RNG). `load_weights` walks the state dict for `*.train_cols` and
re-registers buffers of a submodule it does not own. Rewrite:
`read_checkpoint(path, device) -> dict` (load only); the loaders build with
`seed=0` and call `model.load_state_dict(ckpt["state_dict"])`;
`_InputTransform` resizes its own buffer in `_load_from_state_dict`:

```python
def _load_from_state_dict(self, state_dict, prefix, *args):
    key = prefix + "train_cols"
    if key in state_dict:
        self.train_cols = torch.empty_like(state_dict[key])
    super()._load_from_state_dict(state_dict, prefix, *args)
```

`load_weights` and the `Callable` import go; the built weights are
overwritten, so numerics are identical.

## B7. Sources and the VC propensity share four side-column hooks (pure, x-module)

modules.py:264-282, 733-766; flow.py:353-378, 381-391; fitting.py:391-417

```python
def _list_side_columns(self) -> tuple[str, ...]:
    return self.context
def _check_column(self, node_name: str, col: str, values) -> None:
def _compute_live_side(self, flow, values: dict, n: int) -> dict:
    return {}
def _list_extra_columns(self, flow) -> list[str]:
    return list(self.context)
```

Two concepts behind one protocol: the base returns the sources twice under
two names, while `Node.context` already gives them; the other overrides
exist for one subclass. The generic loop in fitting.py:409-416 then raises a
message that hard-codes "the centered VC ... propensity column", which shows
the abstraction does not hold. `VC._compute_live_side` calls the private
`flow._compute_propensity`. Rewrite: callers read sources from
`Node.context` (tensorize, fit columns, query columns); the hooks default to
`()` / `{}` and carry the propensity only; fold the missing-column error into
VC's `_check_column` (rename `_check_side_columns(node_name, df)`) so the
generic code has no VC text. Numerics identical.

## B8. VC guards a missing propensity with a RuntimeError that duplicates Python's KeyError (api)

modules.py:682-687

```python
if self.propensity_col and self.propensity_col not in feats:
    raise RuntimeError(
        f"centered VC term on {self.key!r} needs its propensity "
        f"column {self.propensity_col!r}. Internal callers inject it; "
```

The message says it guards internal callers; every user path (fit,
`nll`, queries) checks or injects the column first (fitting.py:409-414,
flow.py:353-368). `feats[self.propensity_col]` raises `KeyError('ps')` on
its own, the same pattern as the rejected signature check. Delete the
guard and the `RuntimeError` section of `Node.theta_shift`
(nodes.py:525-529). test_vc_centered.py:204 asserts `RuntimeError`, so this
needs the user's go (hard rule on test assertions).

## B9. Every shift subclass sets `key` and `parents` by hand (pure)

modules.py:303-304, 522-523, 573-575, 623-624

```python
self.key = term.parents[0]
self.parents = tuple(term.parents)
...
self.key = "+".join((*self.parents, *term.context))
```

Shared behaviour belongs in the base. `ShiftModule.__init__(self, term)`
sets `self.parents = tuple(term.parents)`; `key` is a base property
`"+".join((*self.parents, *self.context))`, which already gives LS's key
(one parent, no context); VC overrides `key` to `self.parents[0]`. The custom
shifts in tests repeat the same two lines four times and would shrink too.
No RNG between these assignments, so the stream is unchanged.

## B10. The `init=` rule picks layers by "direct parent is MLP or a term module" (numerics, narrow)

flow.py:239-249, 133-147

```python
mods = dict(node.named_modules())
for path, m in mods.items():
    owner = mods[path.rpartition(".")[0]]
    if isinstance(m, nn.Linear) and isinstance(owner, (MLP, TermModule)):
        _init_linear(m, self.init)
```

Clever code whose docstring needs eleven lines of exceptions (a
`ModuleList` CI keeps its weights, `CS(net=nn.Linear)` is redrawn, a custom
`nn.Sequential` is not). Plain rule: re-draw the layers of every `MLP` and
the LS weight.

```python
for m in node.modules():
    if isinstance(m, MLP | LinearShiftModule):
        for layer in m.modules():
            if isinstance(layer, nn.Linear):
                _init_linear(layer, self.init)
```

Same draws in the same order for every default spec (an MLP's linear layers
are its direct children); results change only for `init != "torch"` with
`net=nn.Linear` or a user `nn.Linear` subclass. Check with
test_api_papercuts.py and test_statedict_stability.py. Also loop over
`node.shifts.values()` for `post_init` (see B23).

## B11. Callbacks tell a node from a flow by a getattr fallback (pure)

callbacks.py:19-21

```python
return list(getattr(target, "nodes", {"": target}).values())
```

Rewrite with an explicit type test (call-time import, as fitting.py does):

```python
from .nodes import Node
return [target] if isinstance(target, Node) else list(target.nodes.values())
```

## B12. A node's level count lives in three attributes (api: undocumented attribute)

nodes.py:329, 340, 342, 499; flow.py:290, 329

```python
self.levels = node_spec.levels        # ordinal only
self.encoding = schema_entry(node_spec)
...
ordinal = {n: nd.levels for n, nd in self.nodes.items() if nd.kind == "ordinal"}
check_level_values(name, [value], self.spec[name].levels)
```

`levels` exists only on ordinal nodes, `encoding` holds the same number,
and `_check_do` reads a third source (`self.spec`). Keep `encoding` (better
named `entry`, the term `schema_entry` uses), drop `levels`:
`minlength=self.encoding`; flow builds
`{n: nd.encoding for n, nd in self.nodes.items() if nd.encoding != "continuous"}`
like `Node.tensorize` does (nodes.py:396), and `_check_do` reads the node.

## B13. `_tensorize(levels=False)` is a mode flag for one call site (pure)

flow.py:266-298, 626

Only `_sample_inputs` passes `levels=False`, for latents. Call the module
function there: `tensorize(u, self.order, {}, self._dtype, self.device)` and
drop the flag and its docstring paragraph.

## B14. `_InputTransform` keeps three parallel dicts and searches a list per call (pure)

modules.py:126-172

```python
self.methods = {c: "callable" if callable(v) else v for c, v in transforms.items()}
self.fns = {c: v for c, v in transforms.items() if callable(v)}
self.blocks = {m: [c for c in self.cols if self.methods[c] == m] for m in (...)}
...
i = self.blocks[method].index(col)
...
self._buffers["train_cols"] = block.detach().to(self.train_cols.device)
```

`forward` runs `list.index` for every column on every batch. Compute
`self.index = {c: self.blocks[self.methods[c]].index(c) for c in self.cols}`
once; assign the buffer as `self.train_cols = ...` (nn.Module routes a
tensor assignment to a registered buffer) instead of writing `_buffers`.
After B1 the `"callable"` block holds user callables only.

## B15. `ShiftModule.scored` is a flag that mirrors `score_columns` (pure, x-module)

modules.py:300, 517, 613; scores.py:106-121

`scored = True` says "score_columns is not empty". scores.py can collect the
columns and raise when the dict is empty: one fact, one place. The error
then follows the tensorize step; KeyError for a missing column can come
first, which is acceptable.

## B16. `VC.l2` has a dead branch and one caller (pure)

modules.py:650-657, 706-713

`l2` returns zeros when `net is None`, but its only caller `regularizer`
returns `None` in that case first. Inline:
`return self.penalty * sum(p.pow(2).sum() for p in self.net.parameters())`
and drop `l2` (the class docstring's `l2()` lines go too).

## B17. `ComplexInterceptModule` is `AdditiveInterceptModule` with one group (api: state-dict paths; numerics narrow)

modules.py:95-109, 426-501

Joint = one group `(a, b)`, additive = groups `(a,), (b,)`; the code differs
only in `net` versus `nets` and `theta_value`. One `NetworkInterceptModule`
with `groups` and `nets` covers both; `intercept_module` keeps only the
"no inputs" branch. State-dict keys change (`intercept.net.*` to
`intercept.nets.0.*`, pinned by test_statedict_stability.py) and, under the
current B10 rule, `init != "torch"` with `net=nn.Linear` changes. Worth it
only together with a planned checkpoint break.

## B18. Private functions sit in the public-functions section (pure)

nodes.py:124, 133

`_read_numeric_column` and `_check_exact_ids` are below
`# %% public functions`; move them to `# %% private functions` (style
order rule).

## B19. `_evaluate_conditional` returns a 4-tuple the callers half discard (pure)

flow.py:393-417, 702, 750

`pmf` drops `nd` and `n`; both callers already have `nd` from `_find_node`
and `n` is `len(df)`. Return `(theta, shift)`.

## B20. Docstrings that argue design or tell history (pure)

- modules.py:296-297 "VC comes last, which is the pinned order".
- modules.py:356-357 "it says so in its own name rather than widening
  `calibrate`" (goes with B4).
- modules.py:465-466 "stays named `nets`, because ... pins the state-dict
  path".
- modules.py:291 lists a subclass's private attributes in the base docstring.
- modules.py:595-597 describes how `fit` scales the penalty (fitting.md's
  subject).
- flow.py:343-350 argues why the wrapper exists ("A query that composed the
  call itself would drop ...").

Cut each to what the code does.

## B21. Shifts are re-sorted by an `order` class attribute on every forward (numerics)

modules.py:301, 614; nodes.py:533

```python
for m in sorted(self.shifts.values(), key=lambda m: m.order):
```

A mechanism to keep VC last in the float sum, re-run each batch. Sum in
formula order and drop `order`: last-bit differences for specs that write a
VC before another shift. Low value; only with a planned baseline update.

## B22. `_sum_validation_nll` is used once and takes the callback only for its name (pure)

callbacks.py:24-39, 160

Make it `EarlyStopping._read_validation_nll(self, model)`; the message uses
`type(self).__name__`. `_list_nodes` stays (two callers).

## B23. Shift modules found by `isinstance` over `modules()` (pure)

flow.py:192-195, 247-249

```python
for m in self.modules():
    if isinstance(m, ShiftModule):
        m.zero_shift()
```

`node.shifts.values()` is the list. Do both steps in `_build_node`
(`zero_shift_networks` passed in): `for m in node.shifts.values():
m.post_init()` then `m.zero_shift()`. Same order of non-random operations.

## B24. `ci_parents` repeats `groups` (api: custom intercept contract)

modules.py:350-351, 406, 447-448, 483-484

`ci_parents` is always the flat `groups`. A base property
`[p for g in self.groups for p in g]` and a class default `groups = ()`
drop four assignments; test_custom_terms.py:244 assigns both and would
assign `groups` only.

## B25. One-line `Node.encode` wrapper (api)

nodes.py:367-373; flow.py:331-336

`Node.encode(values)` is `encode(values, self.encoding)` and has no
node-kind branch, although docs list it among the five kind methods.
`_encode_features` can call `encode(v, self.nodes[name].encoding)`; then
the docs' "five methods" become four plus `nodes.encode`.

## B26. Public method names that are nouns (api, low)

nodes.py:375 `features`, 503 `theta_shift`, 491 `marginal_theta`.
The verb-object rule now holds for every private name; `encode_parents`,
`compute_theta_shift`, `compute_marginal_theta` would extend it. Rename only
if the user wants the rule for public names too.

---

## Cross-module refactors proposed

- B1: flow.py + modules.py (source loading out of `_InputTransform`).
- B2 + B3: modules.py, nodes.py, readouts.py, scores.py, fitting.py, tests'
  custom terms, docs/architecture.md (hook signatures).
- B4: modules.py, nodes.py, optionally transforms.py (`ut` domain).
- B6: nodes.py, flow.py, modules.py (checkpoint loading).
- B7: modules.py, flow.py, fitting.py (side columns).
- B15: modules.py, scores.py.
