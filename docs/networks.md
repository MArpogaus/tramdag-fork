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
  import raises Python's own import error. The class must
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
- **Defaults.** The network's own defaults apply to every keyword that the
  term does not give. The spec does not write them, so an experiment config
  writes every option of its network
  ([`spec_to_dict`][tramdag.spec.spec_to_dict]).
- **Tuples.** Lists become tuples at any depth, also for a user network. The
  network gets a tuple where the spec has a list.
- **Plain values.** Numbers, strings, booleans, lists and mappings keep the
  spec safe for YAML. A class or a function in `net_kwargs` serializes
  through pickle only.
- **A wrong keyword.** The network raises Python's own `TypeError` when the
  flow builds it. A misspelt term option, such as
  `CS("a", input_transfrom="standardize")`, fails there too.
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
  term with `reads_sources` can leave out `net`; the reader rules then skip
  it. At least
  one term reads each source. A source enters a node through one term, so a
  source in the `CI` and in a `CS` of one node raises.
- **The column.** The source column holds one fixed integer ID per row over
  all frames, for example from one mapping of paths to IDs. A factorization
  per frame gives one image different IDs in two frames. An ID must be exact
  in the dtype of the model, so float32 takes the integers up to 2^24. A
  negative or fractional value, a larger integer, or a column that is not
  numeric, raises a `ValueError` that names the column.
- **`load`.** `SourceNode(load=fn)` takes the loader of the source, and
  tramdag calls `fn(ids)` on each batch. `ids` is the source column, of shape
  `(n, 1)`, on the CPU in the dtype of the model. `fn` returns a tensor of
  shape `(n, ...)`, for example an image per row, and tramdag moves it to the
  device of the model. A float output must have the dtype of the model.
  Another dtype is for output that is not float: an `EmbeddingBag` reads
  int64 tokens. tramdag checks the row count and the float dtype, and names
  the source when `load` raises or returns the wrong kind. The batch
  assembly calls `load` once per batch for all the terms that read the
  source, in training and in every query. The checkpoint holds no data of
  the source.
- **`load_npy`.** [`load_npy(path)`][tramdag.sources.load_npy] gives a
  loader of the arrays of the IDs in one `.npy` file, opened memory-mapped at
  each call. New images go into that file under new IDs.
- **A loader of your own.** A loader holds options only, such as a path,
  and reads its data at each call, so it pickles small. Bind the options
  with `functools.partial`. A path or text column needs such a loader, which
  maps the IDs into a corpus. Define the function at module level in an
  importable module, so that a checkpoint loads in another process. The
  keyword `style` of `SourceNode` names a face key of
  [`plot_dag`][tramdag.plots.plot_dag].
- **Every frame.** A fit frame and every query frame carry the source
  columns; a missing one raises a `KeyError` that names it.
  `sample(sources=df)` draws one row per row of `df`.
- **Names.** The key of a `CS` joins its node parents and then its sources
  with `+`. Two shift terms with the same key raise. A name holds no `.`,
  because a module name cannot.
- **Checkpoints and YAML.** A spec writes a source as
  `{"kind": "source", "load": <loader>, "style": <key>}`. A module-level
  function writes its import path, so a spec with such a loader has a YAML
  form. A `partial`, such as the loader of `load_npy`, or another callable
  serializes through pickle only, so the spec has a checkpoint but no YAML
  form. `save` refuses a lambda. The loader of `load_npy` holds the absolute
  path, so a loaded checkpoint reads the images from that path. The flow
  holds the sources, so `Node.save` refuses a node that reads one; save the
  flow.
- **Plots.** `plot_dag` draws a source as a dashed box, labelled `given`.
  [`to_matrix`][tramdag.flow.CausalFlowDAG.to_matrix] shows the nodes only.
- **An example.** The [image notebook](../notebooks/image_shift.py) fits an
  image shift through a `load_npy` source and a `CNN`, adds a loader of
  your own, and runs an image swap.

## An image pipeline

- **Prepare once.** Resize, crop and normalize the images once, before the
  fit, and store the result in the model dtype. A `load` then only reads,
  and no epoch repeats the work.
- **One array, memory-mapped.** Images of one shape go into one `.npy`
  array of shape `(n_images, ...)`, in the order of their IDs.
  [`load_npy`][tramdag.sources.load_npy] reads the rows of a batch from
  it, memory-mapped, so the memory holds one batch of images.
- **One file per ID.** Images of different sizes, or a set too large for one
  array, go into one file per ID. A loader of your own reads the files of
  the IDs and gives one tensor of one shape, for example
  `partial(load_files, folder)` with `load_files(folder, ids)`.
- **Workers.** A loader that reads from disk keeps the fit waiting. With
  `fit(num_workers=)`, other processes load the next batches
  ([fitting.md](fitting.md#path-a-stochastic-optimization-with-fit)). On
  Linux they fork, so the loader needs no pickling. Where processes spawn,
  the loader must pickle: a module-level function or a `partial` of one.
- **A frozen encoder.** The cheap route runs a pretrained encoder once over
  all images, stores the embeddings in one array, and reads them with
  `load_npy` into a small network.

## Input scaling

- **On the node.** `ContinuousNode(input_scale=)` sets how every network
  that reads the node sees its column: `"minmax"`, `"standardize"` or a
  callable ([model.md](model.md#the-three-knobs)). Each network reader of
  the node sees the same scaled column. An `LS` and the treatment of a `VC`
  read the raw column. An ordinal node enters one-hot and takes no scale. A
  source takes no scale: its `load` gives what the network reads.
- **The statistics.** The first fit freezes the statistics from the node's
  own training column, in the node's state dict. The scaling warning names
  every continuous parent without an `input_scale` that a network reads. It
  checks no source.
- **A node alone.** A node reads its parents as the flow's parent nodes
  represent them. A lone `Node` has no parent nodes and reads its parents
  raw or one-hot. So `Node.save` refuses a node with a scaled parent, as it
  refuses a node that reads a source; save the flow. A node that reads a
  scaled parent fits only after a calibration of that parent: fit the flow,
  or call `calibrate` of the parent first.
- **A callable.** tramdag calls it as `fn(x, train)`. `x` is the column, of
  shape `(n, 1)`, in the dtype and on the device of the model. `train` is
  the frozen training column. The callable returns a tensor in the dtype of
  `x` and on its device. A callable keeps the width of the column; tramdag
  does not check it.
- **Queries.** The scale also runs at query time. So a random augmentation
  belongs in the network, under `self.training`, not in the scale.
- **Pickling.** A callable serializes through pickle only, so a spec with a
  callable has no YAML form. The callable must be a module-level function
  or an instance of a module-level class.

## Limits

- **Memory.** `load` gives the images of one batch at a time: a batch of
  the fit, a chunk of its validation or a chunk of a query. Pass a query
  `batch_size=` for a large frame ([fitting.md](fitting.md#memory-and-disk)).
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
