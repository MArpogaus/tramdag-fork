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
  with shape `(n, n_in)`, after the `input_transform` of the term. A
  continuous parent fills one column and an ordinal parent one one-hot
  column per level, so a network can slice `x`.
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
  [`Bernstein`][tramdag.transforms.Bernstein].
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
  `CS("a", input_transfrom="Standardize")`, fails there too.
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
  [`SourceNode`][tramdag.spec.SourceNode]. The spec does not model it. It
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
  int64 tokens. tramdag checks the row count and the float dtype of what
  `load` returns. `fit_jointly` and every
  query call `load` once per batch for all the nodes that read the source.
  `fit` calls it once per batch of each reading node. The checkpoint holds
  no data of the source.
- **`load_npy`.** [`load_npy(path)`][tramdag.sources.load_npy] gives a
  loader of the arrays of the IDs in one `.npy` file, opened memory-mapped at
  each call. New images go into that file under new IDs.
- **A loader of your own.** A loader holds options only, such as a path,
  and reads its data at each call, so it pickles small. Bind the options
  with `functools.partial`. A path or text column needs such a loader, which
  maps the IDs into a corpus. Define the function at module level in an
  importable module, so that a checkpoint loads in another process.
- **Every frame.** A fit frame and every query frame carry the source
  columns; a missing one raises a `KeyError` that names it.
  `sample(sources=df)` draws one row per row of `df`.
- **Names.** The key of a `CS` joins its node parents and then its sources
  with `+`. Two shift terms with the same key raise. A name holds no `.`,
  because a module name cannot.
- **Checkpoints and YAML.** A spec writes a source as
  `{"node": "SourceNode", "load": <loader>}`. A module-level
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
  image shift through a `load_npy` source and a `CNN`. It also adds a loader
  of your own and runs an image swap.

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
  the IDs and gives one tensor of one shape.
- **Workers.** A loader that reads from disk keeps the fit waiting;
  `num_workers=` loads in other processes
  ([fitting.md](fitting.md#path-a-stochastic-optimization-with-fit)). A
  worker that forks needs no pickling. Where the start method of
  `multiprocessing` is not `fork`, the loader must pickle: a module-level
  function or a `partial` of one.
- **A frozen encoder.** The cheap route runs a pretrained encoder once over
  all images and stores the embeddings in one array. `load_npy` then reads
  them into a small network.

## Input transforms

- **On the term.** `input_transform=` on `I`, `CS` or `VC` sets how the
  term's network reads its parents: `"MinMax"`, `"Standardize"` or a subclass
  of [`InputTransform`][tramdag.transforms.InputTransform]
  ([model.md](model.md#the-three-knobs)). One transform acts on the whole
  tabular input of the network, the parents joined in written order, column
  by column. An additive `CI` builds one per parent network. A `VC`
  transforms its modifiers; the treatment and an `LS` read the raw column.
  An ordinal parent enters one-hot, and the transform also acts on its
  columns, so each level must occur in the training rows. A source takes
  none: its `load` gives what the network reads.
- **The statistics.** The first fit freezes the statistics from the training
  rows, in the state dict of the term. A column that is constant over the
  training rows gives no scale, so `MinMax` and `Standardize` refuse it with
  a `ValueError`. The scaling warning names every continuous parent that a
  network without an `input_transform` reads. It checks no source.
- **A node alone.** A lone node holds the transforms of its networks. So a
  lone node that reads no source fits, saves and loads the same as in a flow.
- **A custom transform.** A subclass of `InputTransform` takes the width of
  the tabular input in `__init__`. It gets the input, of shape `(n, width)`,
  in the dtype and on the device of the model. `calibrate(x)` freezes its
  statistics from the training rows, as buffers of shape `(width,)`;
  `forward(x)` applies them to a batch. A transform without statistics
  overrides `forward` only. A transform can treat each column its own way,
  for example scale one parent and keep another raw.
- **Queries.** The `input_transform` also runs at query time. So a random
  augmentation belongs in the network, under `self.training`, not in the
  transform.
- **Saving.** A spec writes the import path of its transform class, so
  define the class at module level.

## Limits

- **Memory.** `load` gives the images of one batch at a time: a batch of
  the fit, a chunk of its validation or a chunk of a query. For a large
  frame, pass a query `batch_size=`
  ([fitting.md](fitting.md#memory-and-disk)).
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
