# Term networks

The terms `CI`, `CS` and `VC` each read their inputs through a network. This
guide holds the contract of such a network, the options that build it and the
shipped networks. It also holds the sources. A source is a given input outside
the DAG, such as an image, that a network reads.
[model.md](model.md) holds the terms and what they mean, and
[what the model cannot do](model.md#what-the-model-cannot-do) with sources.

## The network contract

- **The class.** `net=` takes an `nn.Module` class or its import path, by
  default [`MLP`][tramdag.networks.MLP]. A bare name, such as `"CNN"`, names
  a class in [`networks`][tramdag.networks]. The spec holds the class, a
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
- **The call.** tramdag calls the network as `net(x, *sources)`. `x` holds
  the parents that are nodes, in written order, in the dtype of the model,
  with shape `(n, n_in)`. A continuous parent fills one column and an
  ordinal parent one one-hot column per level, so a network can slice `x`.
  Without such parents, `x` has the width 0. One tensor per source parent
  follows, in written order: the `load` of the source. The network returns
  `(n, n_out)`. Any other shape raises a `ValueError` that names the term.
- **A shift network.** A constant in the output of a `CS` network is not
  identified, because the intercept holds it
  ([interpretation.md](interpretation.md#continuous-nodes-density-and-one-fitted-shift)).
- **An intercept network.** Only the intercept must be invertible, and only
  in the node's own value. A network needs to be differentiable in its
  parameters only. An intercept network returns unconstrained values, and
  the transform of the node makes them monotone, as in
  [`BernsteinUT`][tramdag.transforms.BernsteinUT].
- **`zero_output()`.** The method is optional. The head of a `VC` needs it,
  because the head starts at 0 at construction and after `init=`. A `CS`
  network needs it under `zero_shift_networks=True`; the parameter of
  [`CausalFlowDAG`][tramdag.flow.CausalFlowDAG] says so.
- **Initialization.** The `init` parameter of
  [`CausalFlowDAG`][tramdag.flow.CausalFlowDAG] holds the rule for which
  layers of a user network `init=` re-draws.

## Network keywords

- **The keywords.** `I`, `CI`, `CS` and `VC` pass each keyword that is not
  an option of the term to the network, as in `CS("a", units=(16,))`. The
  term stores them as the mapping `net_kwargs`, and a checkpoint and a YAML
  file write that mapping.
- **The `MLP` preset.** For `MLP`, the keywords merge over the preset of the
  term, its class attribute `net_preset`. Each preset sets `units`,
  `activation` and `batch_norm`.
  [code-map.md](code-map.md#decisions-behind-the-training-defaults) holds the
  reasons. A term that sets only `units` keeps the other two entries of the
  preset.
- **Any other class.** It gets the keywords as written. An experiment config
  writes every option of its network, because the spec does not write the
  own defaults of the class. [`spec_to_dict`][tramdag.spec.spec_to_dict]
  holds that fact.
- **Tuples.** Lists become tuples at any depth, also for a user network. The
  network gets a tuple where the spec has a list.
- **Plain values.** Numbers, strings, booleans, lists and mappings keep the
  spec safe for YAML. A class or a function in `net_kwargs` serializes
  through pickle only.
- **A wrong keyword.** The term checks the keywords against the signature
  of `net` when tramdag builds the term, and raises a `TypeError`. A
  misspelt term option, such as `CS("a", input_transfrom="standardize")`,
  fails there too. A class that takes `**kwargs` accepts every keyword, so
  for it the check finds nothing.
- **A name clash.** A keyword that names an option of the same term, such
  as `transform` on `I` or `penalty` on `VC`, sets that option without a
  warning. It cannot reach the network, so give the network class another
  name for that argument.

## The shipped networks

- **`MLP`.** [`MLP`][tramdag.networks.MLP] is the default network of `CI`,
  `CS` and the `VC` head. It reads the parents only.
- **`CNN`.** [`CNN`][tramdag.networks.CNN] reads the parents and one image
  source: `CS("img_id", net=CNN)`. Convolution blocks and global average
  pooling take an image of any size, and `dims=3` takes a volume. A bias-free
  head reads the pooled features joined with `x`. The image has the shape
  `(n, channels, *axes)`, or `(n, *axes)` with one channel. An image with
  more channels, such as RGB, needs `in_channels=3`.

## Sources

- **A given input.** A source is a spec entry next to the nodes, a
  [`SourceNode`][tramdag.sources.SourceNode]. The spec does not model it. It
  is not in the likelihood, and the flow never samples or abducts it.
  [model.md](model.md#what-the-model-cannot-do) says what a query then
  means. A numeric covariate outside the DAG is a root node
  `ContinuousNode()`, not a source.
- **Who reads it.** A `CI` or a `CS` names a source as a parent:
  `CS("img_id", net=CNN)`. The term needs its own `net=`, because the default
  `MLP` reads the parents only. `LS`, `VC`, an additive `CI` and a custom
  term refuse a source; the term attribute `reads_sources` says so. A custom
  term with `reads_sources` can leave out `net` and `input_transform`; the
  reader rules then skip them. At least
  one term reads each source. A source enters a node through one term, so a
  source in the `CI` and in a `CS` of one node raises.
- **The column.** The source column holds one fixed integer ID per row over
  all frames, for example from one mapping of paths to IDs. A factorization
  per frame gives one image different IDs in two frames. An ID must be exact
  in the dtype of the model, so float32 takes the integers up to 2^24. A
  negative or fractional value, a larger integer, or a column that is not
  numeric, raises a `ValueError` that names the column.
- **`load`.** tramdag calls `load(x)` of the source on each batch. `x` is the
  source column, of shape `(n, 1)`, in the dtype and on the device of the
  model. `load` returns a tensor of shape `(n, ...)` on the device of `x`, for
  example an image per row. A float output must have the dtype of the model.
  Another dtype is for output that is not float: an `EmbeddingBag` reads
  int64 tokens. tramdag checks the row count and the float dtype, and names
  the source when `load` raises or returns the wrong kind. The `load` is the
  input transform of that column, so an `input_transform` entry for a source
  raises. The frozen statistics, the query-time run and the pickling of
  [input transforms](#input-transforms) apply.
- **`ImageSourceNode`.** [`ImageSourceNode`][tramdag.sources.ImageSourceNode]
  reads the images of the IDs from one `.npy` array, opened memory-mapped
  at each call. New images go into that file under new IDs.
- **A new source type.** Subclass `SourceNode` at module level in an
  importable module and define `load`. The options are the keyword
  arguments of `__init__`, assigned to `self`. A source holds options only,
  such as a path, and reads its data at each `load` call, so it pickles
  small. Options are plain values, which keep the spec safe for YAML, as
  for `net_kwargs`. Sequences come back as tuples. A
  path or text column needs such a source, whose `load` maps the IDs into a
  corpus. The class attribute `style` names a face key of
  [`plot_dag`][tramdag.plots.plot_dag]; the class name gives the plot label.
- **Every frame.** A fit frame and every query frame carry the source
  columns; a missing one raises a `KeyError` that names it.
  `sample(sources=df)` draws one row per row of `df`.
- **Names.** The key of a `CS` joins its node parents and then its sources
  with `+`. Two shift terms with the same key raise. A name holds no `.`,
  because a module name cannot.
- **Checkpoints and YAML.** A spec writes a source as
  `{"kind": "source", "source": <class>, "options": {...}}`. The class is the
  name of a built-in class or the import path of any other. So a spec with
  sources has a YAML form. `ImageSourceNode` holds the absolute
  `data_path`, so a loaded checkpoint reads the images from that path. The
  flow holds the sources, so `Node.save` refuses a node that reads one; save
  the flow.
- **Plots.** `plot_dag` draws a source as a dashed box.
  [`to_matrix`][tramdag.flow.CausalFlowDAG.to_matrix] shows the nodes only.
- **An example.** The [image notebook](../notebooks/image_shift.py) fits an
  image shift through an `ImageSourceNode` and a `CNN`, adds a source of
  your own, and runs an image swap.

## Input transforms

- **Two forms.** The plain form of `input_transform=` applies one transform
  to every continuous parent that the network reads
  ([model.md](model.md#the-three-knobs-on-a-term)). The mapping form names
  one transform per parent, as a mapping from parent name to transform. A
  parent that the mapping does not name stays raw. A key that is not a
  network input of the term raises a `ValueError` at construction. A source
  takes no transform: its `load` is its transform. So a term whose parents
  are all sources takes no `input_transform`.
- **Ordinal inputs.** An ordinal parent enters one-hot and takes no
  transform. The mapping ignores its key, as the plain form ignores it.
- **The statistics.** The first fit freezes the statistics of each input
  from the training rows. The scaling warning names every continuous parent
  that a network reads raw, also one that a mapping skips. It checks no
  source.
- **A callable.** tramdag calls it as `fn(x, train)`. `x` is the column, of
  shape `(n, 1)`, in the dtype and on the device of the model. `train` is
  the frozen training column. The callable returns a tensor in the dtype of
  `x` and on its device. A transform of a parent keeps the width of the
  column; tramdag does not check it.
- **Queries.** The transform also runs at query time. So a random
  augmentation belongs in the network, under `self.training`, not in the
  transform.
- **Pickling.** A callable serializes through pickle only, so a spec with a
  callable has no YAML form. The callable must be a module-level function
  or an instance of a module-level class.

## Limits

- **Memory.** With large inputs such as images, `load` gives the images of
  all rows at once ([fitting.md](fitting.md#memory-and-disk)). Pass a
  smaller `validation_data` and split a query by rows.
- **Dropout.** A seeded fit repeats the dropout masks on the CPU only
  ([code-map.md](code-map.md#flowpy-the-model)).
- **Batch norm.** A fit updates the batch statistics; the freeze in a user
  network is its own
  ([code-map.md](code-map.md#decisions-behind-the-training-defaults)).
- **Missing values.** An `Int64` column with a missing value raises, as any
  column with a missing value does.

## Reading one term's shift

`shift_curve` reads a term of one parent and no source. For any other term,
the swap difference reads the shift of each row against a reference input.
[interpretation.md](interpretation.md) holds both forms: for a continuous
node in
[its section](interpretation.md#continuous-nodes-density-and-one-fitted-shift),
for an ordinal node in
[its section](interpretation.md#ordinal-nodes-cutpoints-and-the-interventional-pmf).
The [image notebook](../notebooks/image_shift.py) reads the shift of each
image this way.
