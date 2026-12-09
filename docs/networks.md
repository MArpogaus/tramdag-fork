# Term networks

The terms `CI`, `CS` and `VC` each read their inputs through a network. This
guide holds the contract of such a network and the options that build it. It
also holds the context columns: numeric columns outside the DAG that a
network reads.
[model.md](model.md) holds the terms and what they mean.

## The network contract

- **The class.** `net=` takes an `nn.Module` class or its import path, by
  default [`MLP`][tramdag.networks.MLP]. The spec holds the class, a
  checkpoint and a YAML file its path. An instance, a function or a class
  that is not an `nn.Module` raises a `TypeError`. A path that does not
  import raises a `ValueError` that names the import error. The class must
  import from its written path, so define it at module level in an
  importable module ([`spec_to_dict`][tramdag.spec.spec_to_dict]).
- **The build.** tramdag builds the network as
  `net(n_in, n_out, **net_kwargs)`, when it builds the node and again when
  it loads a checkpoint. `n_in` is the width of the parents that the network
  reads. `n_out` is 1 for a `CS` and for the head of a `VC`. For an
  intercept it is the parameter count of the node's transform.
- **The call.** tramdag calls the network as `net(x, *context)`. `x` holds
  the parents in written order, in the dtype of the model, with shape
  `(n, n_in)`. A continuous parent fills one column and an ordinal parent
  one one-hot column per level, so a network can slice `x`. Without parents,
  `x` has the width 0. One tensor per context column follows, in the order
  of `context=`. The network returns `(n, n_out)`. Any other shape raises a
  `ValueError` that names the term.
- **A shift network.** A constant in the output of a `CS` network is not
  identified, because the intercept holds it
  ([interpretation.md](interpretation.md#continuous-nodes-density-and-one-fitted-shift)).
- **An intercept network.** Only the intercept must be invertible, and only
  in the node's own value. A network needs to be differentiable in its
  parameters only. An intercept network returns unconstrained values, and
  the transform of the node makes them monotone, as in
  [`BernsteinUT`][tramdag.transforms.BernsteinUT].
- **`zero_output()`.** The method is optional. The head of a `VC` needs it,
  because the head starts at 0 at construction and after `init=`. The
  `zero_shift_networks` parameter of
  [`CausalFlowDAG`][tramdag.flow.CausalFlowDAG] says when a `CS` network
  needs it.
- **Initialization.** `CausalFlowDAG(init=)` re-draws a linear layer whose
  direct parent is an `MLP` or a term module. The other layers of a user
  network keep their pretrained weights. The `init` parameter of
  [`CausalFlowDAG`][tramdag.flow.CausalFlowDAG] holds the rule.

## `net_kwargs`

- **The `MLP` preset.** For `MLP`, `net_kwargs` merge over the preset of the
  term. Each preset sets `units`, `activation` and `batch_norm`. The
  docstring of each term states its preset, and
  [code-map.md](code-map.md#decisions-behind-the-training-defaults) the
  reasons. A mapping that sets only `units` keeps the other two entries of
  the preset.
- **Any other class.** It gets `net_kwargs` as written. An experiment config
  writes every option of its network, because the spec does not write the
  own defaults of the class. [`spec_to_dict`][tramdag.spec.spec_to_dict]
  holds that fact.
- **Tuples.** Lists become tuples at any depth, also for a user network. The
  network gets a tuple where the spec has a list.
- **Plain values.** Numbers, strings, booleans, lists and mappings keep the
  spec safe for YAML. A class or a function in `net_kwargs` serializes
  through pickle only.
- **A wrong keyword.** It fails when tramdag builds the node, with Python's
  own `TypeError`.

## Context columns

- **Columns outside the DAG.** `context=` on `I` (as `CI`) and on `CS` names
  columns that the network reads and that no node models. The terms `LS`
  and `VC` and the additive intercept take none. A term with context needs
  its own `net=`, because the default `MLP` reads the parents only. So a
  plain numeric column outside the DAG needs a user network, or it becomes
  a root node.
- **Numbers only.** A context column holds numbers. An image enters as one
  fixed integer ID over all frames, for example from one mapping of paths
  to IDs. An input transform then maps the ID to the image. A factorization
  per frame gives one image different IDs in two frames. An ID must be
  exact in the dtype of the model, so float32 takes the integers up to
  2^24. A larger integer, or a column that is not numeric, raises a
  `ValueError` that names the column.
- **Every frame.** A fit frame and every query frame carry the context
  columns; a missing one raises a `KeyError` that names it. `sample` draws
  one row per row of `sample(context=df)`. A counterfactual passes the
  factual rows as `context=` too.
- **Descendants.** A context column on a node that is not the outcome makes
  the queries of its descendants need that column as well.
- **Names.** The key of a `CS` joins its parents and context columns with
  `+`, and two shift terms with the same key raise. A name holds no `.`,
  because a module name cannot.
- **Plots.** `plot_dag` and `to_matrix` show the nodes only, so they leave
  out the context columns.
- **An example.** The [image notebook](../notebooks/image_shift.py) fits an
  image shift through a context column of image IDs.

## What a query means

- **Fixed context.** Every query holds the context of each row fixed. A
  `do` on a parent then gives its effect with the context held fixed. For a
  context column downstream of the parent, a mediator, that is the direct
  effect, not the total effect through the context. For a context column
  upstream of the parent, such as a site, a `do` with fixed context loses
  nothing.
- **No descendants.** A context column must not be a descendant of the node
  that reads it. Otherwise a `do` or a counterfactual on that node is not
  causal.
- **Sampling.** `sample` draws the nodes without a model of how nodes and
  context columns depend on each other. When they depend on each other in
  the data, the drawn marginals differ from the data, as the docstring of
  [`plot_marginals`][tramdag.plots.plot_marginals] says.
- **Counterfactuals.** The counterfactual call passes `context=`, as
  [model.md](model.md#ordinal-nodes) shows.

## Input transforms

- **Two forms.** The plain form of `input_transform=` applies one transform
  to every continuous network input of the term
  ([model.md](model.md#the-three-knobs-on-a-term)). The mapping form names
  one transform per input, as a mapping from input name to transform. An
  input that the mapping does not name stays raw. A key that is not a
  network input of the term raises a `ValueError` at construction. A term
  with context columns takes the mapping form only.
- **Ordinal inputs.** An ordinal parent enters one-hot and takes no
  transform. The mapping ignores its key, as the plain form ignores it.
- **The statistics.** The first fit freezes the statistics of each input
  from the training rows. The scaling warning names every continuous parent
  that a network reads raw, also one that a mapping skips. It checks no
  context column.
- **A callable.** tramdag calls it as `fn(x, train)`. `x` is the column, of
  shape `(n, 1)`, in the dtype and on the device of the model. `train` is
  the frozen training column. The callable returns a tensor in the dtype of
  `x` and on its device. A transform of a parent keeps the width of the
  column; tramdag does not check it. A transform of a context column can
  give any shape, for example an image per row.
- **Queries.** The transform also runs at query time. So a random
  augmentation belongs in the network, under `self.training`, not in the
  transform.
- **Pickling.** A callable serializes through pickle only, so a spec with a
  callable has no YAML form. The callable must be a module-level function
  or an instance of a module-level class.
- **A lookup.** A callable that maps IDs to images holds the path of its
  file, not the data. A lookup that reads its file at each call sees new
  images, so new images go into that file under new IDs.

## Limits

- **Memory.** The validation and every query run one batch over all rows,
  with no data loader and no prefetch
  ([fitting.md](fitting.md#memory-and-disk)).
- **Dropout.** A seeded fit repeats the dropout masks on the CPU only
  ([code-map.md](code-map.md#flowpy-the-model)).
- **Batch norm.** A fit updates the batch statistics; the freeze in a user
  network is its own
  ([code-map.md](code-map.md#decisions-behind-the-training-defaults)).
- **Missing values.** An `Int64` column with a missing value raises, as any
  column with a missing value does.

## Reading one term's shift

`shift_curve` reads a term of one parent and no context. For any other term,
the swap difference reads the shift of each row against a reference input.
[interpretation.md](interpretation.md) holds both forms: for a continuous
node in
[its section](interpretation.md#continuous-nodes-density-and-one-fitted-shift),
for an ordinal node in
[its section](interpretation.md#ordinal-nodes-cutpoints-and-the-interventional-pmf).
The [image notebook](../notebooks/image_shift.py) reads the shift of each
image this way.
