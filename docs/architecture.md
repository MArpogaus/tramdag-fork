# Architecture

The package has thirteen modules and one rule. Term-specific behavior lives on
the term's two classes: its `Term` subclass (the spec) and its module in
`modules.py`. Node-kind behavior lives on the node's spec class: its `encode`
and the likelihood module that its `make_likelihood` builds. Everything else
is framework code.

A node is one conditional TRAM, and the flow holds the nodes in topological
order. A node reads its inputs through the kinds of what it reads. So a lone
node and a node in a flow run the same code.

## Module map
```mermaid
graph TD
    subgraph data["spec"]
        spec["spec.py<br/>DSL: Term + one subclass per term<br/>(Intercept LinearShift ComplexShift<br/>VaryingCoefficient = I LS CS VC),<br/>each holding its module class;<br/>node kinds with encode and make_likelihood<br/>(ContinuousNode OrdinalNode SourceNode),<br/>encode, normalization, topological sort,<br/>(de)serialization"]
        sources["sources.py<br/>load_npy: the loader<br/>of one .npy array"]
    end
    subgraph torch["torch modules"]
        modules["modules.py<br/>one nn.Module per term, built from (term, kinds),<br/>run on (x, n): TermModule hooks,<br/>NetInput, feat_width, run_network,<br/>intercept_module; LinearShiftModule<br/>ComplexShiftModule VaryingCoefficientModule,<br/>SimpleInterceptModule ComplexInterceptModule<br/>AdditiveInterceptModule"]
        networks["networks.py<br/>MLP: the default network<br/>of every networked term,<br/>CNN"]
        transforms["transforms.py<br/>Bernstein/Spline/Affine,<br/>OrdinalCutpoints, ordinal_cutpoints,<br/>InputTransform MinMax Standardize,<br/>logistic latent"]
        nodes["nodes.py<br/>Node: likelihood + intercept + shifts,<br/>inputs, forward, calibrate,<br/>fit, fit_classical, save/load"]
        flow["flow.py<br/>CausalFlowDAG: construct, calibrate (private),<br/>_inputs with live side columns, log_prob,<br/>sample/abduct/pmf/density,<br/>save/load; composes the mixins"]
    end
    subgraph functions["behavior by concern"]
        fitting["fitting.py<br/>train_loop (Adam loop, callbacks),<br/>DataLoader of the sources,<br/>map_chunks, Newton polish, seeded;<br/>FitMixin: fit, fit_jointly,<br/>fit_classical for the flow"]
        readouts["readouts.py<br/>ReadoutsMixin: ls_coefficients,<br/>varying_coefficients, to_matrix, intercept_contributions,<br/>design_matrix, shift_curve,<br/>scores, effect_modifier_scan"]
        scores["scores.py<br/>CRIT_5PCT,<br/>list_default_candidates,<br/>sup_bb_pvalue"]
    end
    callbacks["callbacks.py<br/>Callback, EarlyStopping"]
    plots["plots.py<br/>plot_dag, plot_marginals,<br/>plot_training, plot_varying_coefficients<br/>(matplotlib optional)"]
    utils["utils.py<br/>resolve_name, PlainData"]

    spec --> modules
    spec --> networks
    spec --> transforms
    spec --> utils
    modules --> transforms
    networks --> utils
    nodes --> spec
    nodes --> fitting
    nodes --> modules
    nodes --> callbacks
    flow --> nodes
    flow --> modules
    flow --> networks
    flow --> spec
    flow --> transforms
    flow --> fitting
    flow --> readouts
    fitting --> callbacks
    fitting --> modules
    fitting --> spec
    readouts --> modules
    readouts --> spec
    readouts --> scores
    plots --> spec
```

`modules.py` imports nothing from `spec.py` at run time: it reads the kinds,
`{parent: NodeSpec}`, through each kind's `encode` and `tabular`, and a term's
`parents` and options. That is what lets each term class hold its module class
directly (`LinearShift.module is LinearShiftModule`). `CausalFlowDAG`
composes the mixins `FitMixin` of `fitting.py` and `ReadoutsMixin` of
`readouts.py`. `nodes.py` imports the loop helpers of `fitting.py`, and
`fitting` imports `flow` and `nodes` under `TYPE_CHECKING` only, so the import
graph is acyclic.

## The term contract
```mermaid
classDiagram
    class Term {
        <<spec.py, plain data>>
        name: class attribute, the wire key
        module: class attribute, the module class
        parents
        __init__(*parents, net=None, input_transform=None, **net_kwargs):
            the parents, and the network of a term that gives net;
            without net it refuses network keywords and input_transform
        options: each subclass's keyword arguments, assigned to self
        __repr__(): the only one, every entry as name=value
        check(name, spec)
        edge_parents
        acting_options(ordinal)
        reads_sources
        net: None by default
        input_transform: set with net, else absent
        cells()
        classical
        from_serialized(): spreads net_kwargs into keywords
    }
    Term <|-- Intercept : I
    Term <|-- LinearShift : LS
    Term <|-- ComplexShift : CS
    Term <|-- VaryingCoefficient : VC
    class TermModule {
        <<modules.py, nn.Module>>
        __init__(term, kinds): sets parents and key
        key: tabular parents, then sources, joined by +
        order
        side_columns: column to the node that gives it
        groups, ci_parents: the inputs of the intercept networks
        forward(x, n): theta (n, P) or a shift (n,), in each subclass
        calibrate(x, n)
        check_side_columns(node_name, df)
        parameter_groups()
        regularizer() -> Tensor | None
        post_init()
        zero_shift()
        finalize(x, n)
        score_columns(x, n, dlds)
        split_theta(x, n)
        marginal_start(theta)
    }
    class NetInput {
        <<modules.py, nn.Module>>
        columns, sources, width
        input_transform
        tabular(x, n)
        calibrate(x, n)
        forward(x, n): the inputs of net(x, *sources)
    }
    TermModule <|-- LinearShiftModule
    TermModule <|-- ComplexShiftModule
    TermModule <|-- VaryingCoefficientModule
    TermModule <|-- SimpleInterceptModule
    TermModule <|-- ComplexInterceptModule
    TermModule <|-- AdditiveInterceptModule
    ComplexShiftModule *-- NetInput
    ComplexInterceptModule *-- NetInput
    AdditiveInterceptModule *-- NetInput
    VaryingCoefficientModule *-- NetInput
```

Each module builds its layers in a fixed order under fixed attribute names.
So the state-dict paths (`nodes.<n>.shifts.<key>.…`) and the seeded RNG stream
are stable. A module holds its network at `net` (one per parent at `nets` for
an additive intercept) and what the network reads at `net_input` (`net_inputs`).
`tests/test_statedict_stability.py` pins the paths.

A new network needs no new term: a term takes any `nn.Module` class as `net=`
([networks.md](networks.md)). A new term behavior is two classes:

- a `TermModule` subclass with `__init__(term, kinds)`, which calls
  `super().__init__(term, kinds)` and builds its layers. An intercept module
  takes `n_params` as a third argument. A network reads its inputs through a
  `NetInput(term, kinds, parents)`, which splits the parents into the tabular
  columns and the sources and holds the term's `input_transform`. The
  subclass defines `forward(x, n)` and overrides only the hooks that differ;
- a `tramdag.Term` subclass with `name` and `module` as class attributes
  (`__init_subclass__` refuses one without). Its options are the keyword
  arguments of its `__init__`, assigned to `self` after
  `super().__init__(*parents)`; its rules are the checks after that, plus
  `check` and `edge_parents`. A term with a network takes `net`,
  `input_transform` and the network keywords as `**net_kwargs`, and passes
  them to `super().__init__`. A term with `reads_sources = True` can name a
  source as a parent. The normalization finds the intercept of a formula by
  `isinstance(term, Intercept)`.

The hooks of a term module read `x`, the node's view of a batch.
[`Node.inputs`][tramdag.nodes.Node.inputs] maps each parent and source to the
`encode` of its kind. It adds the side columns that the batch holds. A loop
or a query encodes each column once for all the nodes it serves.

- `NetInput` gives a network its inputs: the tabular columns joined, through
  the `input_transform`, then one tensor per source.
- `calibrate(x, n)` freezes the statistics of each `NetInput` on the training
  rows, without the sources.
- `finalize(x, n)` runs after the `on_fit_end` callbacks, on the training
  rows, without the sources.
- `score_columns(x, n, dlds)` gives `{column: (n,) numpy array}`.
- A side column is a frame column beyond the parents and sources, such as
  the propensity of a centered `VC`. `side_columns` maps it to the node that
  gives its value in a query. Training reads it from the frame, and
  `check_side_columns(node_name, df)` refuses a bad training frame with a
  `ValueError`. A query fills it live from the fitted node
  (`CausalFlowDAG._inputs`). The base class holds every hook with a default,
  and a term overrides only the ones it needs.

## Node kinds

A spec holds two families of entries. The modelled nodes are
`ContinuousNode` and `OrdinalNode`. A source is a `SourceNode` with its
loader, a given input that the spec does not model
([networks.md](networks.md#sources)).

`CausalFlowDAG.__init__` builds each node from its spec entry and the whole
spec as the kinds. So each node keeps the kind of each parent and source it
reads. `flow.spec` keeps the written form for `save`, the plot and equality.
The topological order and `to_matrix` leave out the sources.

A node kind is a `NodeSpec` subclass, plain data. It gives three things.

- `encode(x)`: the tensor of the batch values `x`. A continuous node gives
  one column, an ordinal node one-hot, and a source the checked output of
  its `load`. An `LS`, a `VC` treatment and a network read this form.
- `tabular`: whether a network reads the kind as columns of its tabular input.
  A source says no: it enters the network as a tensor of its own.
- `make_likelihood()`: the likelihood module of a modelled node. A
  continuous node builds its monotone transform, an ordinal node
  `OrdinalCutpoints`. Both give `n_params`, `calibrate`, `log_prob`,
  `sample`, `abduct`, `dl_ds` and `marginal_init_theta`
  ([scores.md](scores.md) for `dl_ds`).

One `Node` class runs every kind and holds no kind branch. A custom kind
subclasses a node class and overrides `encode`; the wire form names it by
its import path. Other code checks the node class with `isinstance` to
check, convert or display values.

## Guards that pin all of this

- `tests/tools/statedict_smoke.py`: seeded per-DGP state dicts, bit-compared.
- `tests/tools/fingerprint.py`: the fits, log-likelihoods and samples of two
  small flows, bit for bit against `tests/tools/fingerprint_baseline.txt`.
- The inline DGP truths (`tests/conftest.py`) and the regex-pinned refusals.
- `experiments/ground_truth/*.json`: the CI-checked replications with
  wall-time tripwires. Centers move only with a documented reason.
