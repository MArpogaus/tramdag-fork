# Code map: every module of `src/tramdag/`

This page lists each module with its role and the decisions behind it. The
[API pages](api/tramdag.md) document every signature and default. Names in
parentheses are private machinery and are not part of the API.

## `spec.py`: declare the model

Every term is a `Term` subclass under its pythonic name. The paper's symbol is
the same object, so `LS is LinearShift`. A spec is plain data: it holds no
tensors, so it serializes and compares without torch.

| Name | Role |
|----------------------------------|------------------------------------------------------------------------------|
| [`Term`][tramdag.spec.Term] | One additive term of a node's transformation. `+` on terms builds plain lists. The contract for a custom term is in [architecture.md](architecture.md). |
| [`SI()`][tramdag.spec.SI] / [`CI()`][tramdag.spec.CI] / [`Intercept`][tramdag.spec.Intercept] | `Intercept` (`I`) is the one intercept class. `SI` and `CI` are its two spellings with the arity checked. |
| [`LinearShift`][tramdag.spec.LinearShift] / [`ComplexShift`][tramdag.spec.ComplexShift] / [`VaryingCoefficient`][tramdag.spec.VaryingCoefficient] | The three shifts: an interpretable coefficient, a network, and the penalized treatment-effect head ([varying-coefficients.md](varying-coefficients.md)). |
| [`ContinuousNode`][tramdag.spec.ContinuousNode] / [`OrdinalNode`][tramdag.spec.OrdinalNode] / [`SourceNode`][tramdag.spec.SourceNode] | The node kinds. Each gives `encode`, `tabular` and, when modelled, `make_likelihood` ([architecture.md](architecture.md#node-kinds)). A source's `load(ids)` gives the network input of each row ([networks.md](networks.md#sources)). The plain helper `encode(kinds, batch)` encodes a batch through the kinds. |
| [`validate_and_sort()`][tramdag.spec.validate_and_sort] | Edge-ownership validation, the rules of the sources, plus topological sort (`graphlib.TopologicalSorter`). The order makes the flow triangular and leaves out the sources. The sort emits ready nodes in sorted batches, so the order is deterministic. |
| [`spec_to_dict()`][tramdag.spec.spec_to_dict] / [`spec_from_dict()`][tramdag.spec.spec_from_dict] | Checkpoint (de)serialization. A node entry is its class and its constructor keywords. A custom term or node class, a `net`, an `input_transform` and a module-level function write their import path. So a checkpoint loads without a registry. A `partial` or another callable pickles. `strict=True` refuses a term that omits a shaping option (`Term.acting_options`). |

## `sources.py`: the loaders of sources

| Name | Role |
|----------------------------------|------------------------------------------------------------------------------|
| [`load_npy()`][tramdag.sources.load_npy] | A loader of the images of the integer IDs, from one `.npy` array. |

## `transforms.py`: the map h, the ordinal likelihood, the input transforms

| Name | Role |
|----------------------------------|------------------------------------------------------------------------------|
| [`logistic_log_prob()`][tramdag.transforms.logistic_log_prob] / [`sample_logistic()`][tramdag.transforms.sample_logistic] / [`logistic_icdf()`][tramdag.transforms.logistic_icdf] | The TRAM base distribution, the standard logistic. zuko has none ([zuko-upstream.md](zuko-upstream.md)). |
| [`Bernstein`][tramdag.transforms.Bernstein] / [`Spline`][tramdag.transforms.Spline] / [`Affine`][tramdag.transforms.Affine] | The three transforms of a continuous node ([model.md](model.md#the-three-knobs)). |
| [`OrdinalCutpoints`][tramdag.transforms.OrdinalCutpoints] | The likelihood module of an ordinal node, with the members of the continuous transforms: its inverses and `pmf`. The log probability is in log space ([model.md](model.md#ordinal-nodes)). |
| [`InputTransform`][tramdag.transforms.InputTransform] / [`MinMax`][tramdag.transforms.MinMax] / [`Standardize`][tramdag.transforms.Standardize] | How one network reads its whole tabular input, column by column. `InputTransform(width)` is the identity ([networks.md](networks.md#input-transforms)). |

## `flow.py`: the model

[`CausalFlowDAG`][tramdag.flow.CausalFlowDAG] holds one
[`Node`][tramdag.nodes.Node] per variable in topological order. Construction
seeds each node's weights from the constructor seed and the node's name. A node
starts from the same weights in every spec that contains it. `Node(seed=)` uses
the same stream, so a lone node starts from the weights it has in the flow.
Without a seed, the weights come from torch's global RNG. `fitting.seeded` holds
this seeding. It runs in `torch.random.fork_rng`, so construction does not
change torch's global RNG state. Each random act takes its own seed: the
constructor for the weights and `fit(seed=)` for the shuffle of every node.
`fit(seed=)` also seeds the random draws of the networks during the fit,
such as dropout. `sample(seed=)` and `abduct(seed=)` seed the latent draws.
The seeding sets the CPU generator only. On CUDA, dropout draws from the CUDA
generator, so a seeded fit repeats its dropout masks on the CPU only. The
class composes `FitMixin` and `ReadoutsMixin`. The modules below list their
methods.

- The constructor builds each node from its spec entry and the whole spec as
  its kinds ([architecture.md](architecture.md#node-kinds)). `flow.sources`
  maps the name of each source to its entry.
- `CausalFlowDAG.outcome()` gives the one node without children.
- `sample` covers observational, interventional (`do=`, graph mutilation) and
  counterfactual (`u=`) sampling. `sample(sources=)` gives the rows of the
  sources. `abduct` recovers the latents. `pmf` and
  `density` give the analytic conditionals.
- `save` and `load` write checkpoints with the nodes' histories and
  provenance. `load` refills the histories and needs the weights of every
  node in the checkpoint.
- The flow calibrates every node before the first fit and rolls the flags
  back when a node refuses the frame. A query encodes each chunk of rows once
  through the spec. `_inputs` gives each node its view and fills the binary
  propensity of a centered `VC` from the fitted treatment node.

## `modules.py`: the term modules

There is one module class per term, and the term class holds it as `module`
(`ComplexShift.module is ComplexShiftModule`). The module holds the term's
network and owns the runtime hooks ([architecture.md](architecture.md)).
Every module runs on `(x, n)`: the node's encoded view of a batch and its row
count.

| Name | Role |
|----------------------------------|------------------------------------------------------------------------------|
| [`TermModule`][tramdag.modules.TermModule] | The base of the term modules: every hook with its default. |
| [`NetInput`][tramdag.modules.NetInput] | What one network reads: its tabular columns through the term's `input_transform`, then its sources. |
| [`LinearShiftModule`][tramdag.modules.LinearShiftModule] | A linear layer without bias, because the intercept slot owns the constant. `.weight` is the interpretable coefficient. |
| [`ComplexShiftModule`][tramdag.modules.ComplexShiftModule] / [`VaryingCoefficientModule`][tramdag.modules.VaryingCoefficientModule] | The network shift and the varying-coefficient head. |
| [`intercept_module()`][tramdag.modules.intercept_module] | The one factory for the intercept slot: a free theta, one joint net, or one net per parent summed in coefficient space. |

## `networks.py`: the shipped networks

The default architectures replicate the PyTorch reference
[buehlpa/TramDag](https://github.com/buehlpa/TramDag), file `tram_models.py`,
so a fitted model stays comparable to it. They are not the paper's nets, which
[paper-replication.md](paper-replication.md) lists per experiment.

| Name | Role |
|----------------------------------|------------------------------------------------------------------------------|
| [`MLP`][tramdag.networks.MLP] | The default network of `CI`, `CS` and the `VC` head: hidden layers and a bias-free output layer. `zero_output()` zeroes the output layer. |
| [`CNN`][tramdag.networks.CNN] | Convolution blocks, global average pooling and a bias-free head over one image source and the parents. It has no counterpart in the reference. |

## `nodes.py`: the node model

[`Node`][tramdag.nodes.Node] is one sub-model per variable, a TRAM regression
on its parents. `tramdag.Node` exports it. It builds its terms through
each term's `module` and its `likelihood` through the spec's
`make_likelihood`; it holds no kind branch
([architecture.md](architecture.md#node-kinds)). `kinds` holds the kind of
each parent and source it reads. `inputs` gives the node's view of a batch,
and `forward(x, n)` the transform parameters and the shift. The shared
helpers (`tensorize`, the column checks and the checkpoint writer) serve both
the node and the flow.

## `fitting.py`: the loop helpers and `FitMixin`

[`Node.fit()`][tramdag.nodes.Node.fit] and
[`Node.fit_classical()`][tramdag.nodes.Node.fit_classical] fit one node with
the helpers of this module. The flow's
[`fit()`][tramdag.flow.CausalFlowDAG.fit] and
[`fit_classical()`][tramdag.flow.CausalFlowDAG.fit_classical] loop over the
nodes, through `FitMixin`, serially or in `n_jobs` forked processes.
[`fit_jointly()`][tramdag.flow.CausalFlowDAG.fit_jointly] trains all nodes in
one loop; it shares `train_loop` with `Node.fit`. Each batch encodes every
column once through the kinds that the nodes read. A `DataLoader` over the
batches of the seeded shuffle runs the loads of the sources, in
`num_workers` processes. `map_chunks` runs the validation and the queries
in chunks of rows. The mechanics
are in [fitting.md](fitting.md).

## `readouts.py`: `ReadoutsMixin`

The read-out methods (`varying_coefficients`, `ls_coefficients`, `to_matrix`,
`intercept_contributions`, `design_matrix`, `shift_curve`, `scores`,
`effect_modifier_scan`) live here once and are methods of the flow through the
mixin. [`scores()`][tramdag.flow.CausalFlowDAG.scores] and
[`effect_modifier_scan()`][tramdag.flow.CausalFlowDAG.effect_modifier_scan]
are the analytic scores and the fluctuation scan ([scores.md](scores.md)). The
per-term score columns come from each term's `score_columns` hook.

## `scores.py`: the score helpers

The module holds the default candidates of the scan and
[`sup_bb_pvalue()`][tramdag.scores.sup_bb_pvalue], the p-value of the scan
statistic.

## `callbacks.py`: the shipped `fit` callbacks

[`EarlyStopping`][tramdag.callbacks.EarlyStopping] is the only shipped
callback. Anything else is torch's `lr_scheduler` and a few lines of callback
([fitting.md](fitting.md)).

## `plots.py`: the figures

matplotlib is optional (`tramdag[plots]`) and the first plot
call imports it, never the package import.
[`plot_dag()`][tramdag.plots.plot_dag],
[`plot_marginals()`][tramdag.plots.plot_marginals],
[`plot_training()`][tramdag.plots.plot_training] and
[`plot_varying_coefficients()`][tramdag.plots.plot_varying_coefficients] each
take `ax=` to draw into a given layout. `plot_dag` draws every edge by the term
that owns it, and every source by its family, so a new loader needs no plot
code.

## `utils.py`: the shared helpers

[`resolve_name()`][tramdag.utils.resolve_name] turns a class or function option
into its object, by class, by name in a module or by import path, and
[`PlainData`][tramdag.utils.PlainData] is the comparable, hashable base of the
spec classes. `networks.md` holds the rule of the options.

## What is *not* in the package

Three groups of files are research code:

- the SCM generators
- the frozen datasets
- the replication scripts

They live in [`experiments/`](../experiments/), outside the installed package;
[`experiments/README.md`](../experiments/README.md) describes them and
[`tests/README.md`](../tests/README.md) what the framework tests measure
instead.

## Decisions behind the training defaults

The signatures of the terms and of `MLP` hold the defaults. This list keeps the reasons.

- **Weight initialization is `CausalFlowDAG(init=)`.** Initialization happens
  at construction, so the constructor seed makes the initial weights
  reproducible. `"torch"` is the `nn.Linear` default. `"glorot"` is the Keras
  `Dense` default, the paper's reference, and it is decisive under the paper's
  full-batch protocol. The `init` parameter of
  [`CausalFlowDAG`][tramdag.flow.CausalFlowDAG] holds the rule for which
  layers `init=` re-draws.
  `zero_shift_networks=True` starts every `CS` shift at 0.
- **One `MLP` default for every term.** `units=(64, 128, 64)` and
  `activation="ReLU"` follow the shift network of the PyTorch reference. A
  term that needs another size writes `units`. `"Sigmoid"` and `"Tanh"` are
  the paper's activations. An activation is a `torch.nn` class, by name or
  by class.
- **`batch_norm` is off by default**, because neither reference uses
  it. The term keyword `batch_norm=True` turns it on. It then needs more than
  one row per batch, and inference needs `eval()` mode. `fit` and `load`
  leave the flow there. Batch statistics update during a fit, so a user
  network that must freeze them does so itself.
- **The transform domain** is `transforms.BOUND`, a constant. The order of the
  Bernstein coefficients is in [zuko-upstream.md](zuko-upstream.md).
