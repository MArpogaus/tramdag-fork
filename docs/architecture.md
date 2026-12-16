# Architecture

The package has thirteen modules and one rule. Term-specific behavior lives on the
term's two classes: its `Term` subclass (the spec) and its module in
`modules.py`. Node-kind behavior lives on the node's spec class: its
`encode` and the likelihood module that its `make_likelihood` builds.
Everything else is framework code.

## Module map
```mermaid
graph TD
    subgraph data["spec"]
        spec["spec.py<br/>DSL: Term + one subclass per term<br/>(Intercept LinearShift ComplexShift<br/>VaryingCoefficient = I LS CS VC),<br/>each holding its module class;<br/>node kinds with encode and make_likelihood<br/>(ContinuousNode OrdinalNode SourceNode),<br/>normalization, topological sort, (de)serialization"]
        sources["sources.py<br/>load_npy: the loader<br/>of one .npy array"]
    end
    subgraph torch["torch modules"]
        modules["modules.py<br/>one nn.Module per term, built from (term, schema):<br/>ShiftModule/InterceptModule hooks,<br/>intercept_module, feat_width;<br/>LinearShiftModule ComplexShiftModule<br/>VaryingCoefficientModule,<br/>SimpleInterceptModule ComplexInterceptModule<br/>AdditiveInterceptModule"]
        networks["networks.py<br/>MLP: the default network<br/>of every networked term,<br/>CNN"]
        transforms["transforms.py<br/>Bernstein/Spline/Affine,<br/>OrdinalCutpoints, ordinal_cutpoints,<br/>MinMax/Standardize, logistic latent"]
        nodes["nodes.py<br/>Node: intercept + shifts + likelihood,<br/>input transform, encode_transform,<br/>log_prob, sample, abduct,<br/>calibrate, fit, fit_classical,<br/>save/load"]
        flow["flow.py<br/>CausalFlowDAG: construct, resolve the sources,<br/>calibrate (private), log_prob,<br/>sample/abduct/pmf/density,<br/>save/load; composes the mixins"]
    end
    subgraph functions["behavior by concern"]
        fitting["fitting.py<br/>train_loop (Adam loop, callbacks),<br/>batch assembly, DataLoader of the sources,<br/>map_chunks, Newton polish, seeded;<br/>FitMixin: fit, fit_jointly,<br/>fit_classical for the flow"]
        readouts["readouts.py<br/>ReadoutsMixin: ls_coefficients,<br/>varying_coefficients, to_matrix, intercept_contributions,<br/>design_matrix, shift_curve,<br/>scores, effect_modifier_scan"]
        scores["scores.py<br/>compute_dl_ds, CRIT_5PCT,<br/>list_default_candidates,<br/>sup_bb_pvalue"]
    end
    callbacks["callbacks.py<br/>Callback, EarlyStopping"]
    plots["plots.py<br/>plot_dag, plot_marginals,<br/>plot_training, plot_varying_coefficients<br/>(matplotlib optional)"]
    utils["utils.py<br/>resolve_name, PlainData"]

    spec --> modules
    spec --> networks
    spec --> transforms
    spec --> utils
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
    readouts --> modules
    readouts --> spec
    readouts --> scores
    plots --> spec
```

`modules.py` imports nothing from `spec.py` at run time: it reads the node's
parent schema, `{parent: NodeSpec}`, through each parent's `encode`, and a
term's `parents` and options. That is what lets each term class hold its
module class directly (`LinearShift.module is LinearShiftModule`).
`CausalFlowDAG` composes the mixins `FitMixin` of `fitting.py` and
`ReadoutsMixin` of `readouts.py`.
`nodes.py` imports the loop helpers of `fitting.py`, and `fitting` imports
`flow` and `nodes` under `TYPE_CHECKING` only, so the import graph is acyclic.

## The term contract
```mermaid
classDiagram
    class Term {
        <<spec.py, plain data>>
        name: class attribute, the wire key
        module: class attribute, the module class
        parents
        __init__(*parents, net=None, **net_kwargs):
            the parents, and the network of a term that gives net;
            without net it refuses network keywords
        options: each subclass's keyword arguments, assigned to self
        __repr__(): the only one, every entry as name=value
        check(name, spec)
        edge_parents
        network_parents: all parents if the term has a net
        acting_options(ordinal)
        reads_sources
        context: the resolved source parents
        net: None by default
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
        context: the source columns
        raw_parents: the parents read outside a network
        _gather_inputs(feats, parents)
        parameter_groups()
        side_columns, and for a term with any: _check_side_columns,
            _list_extra_columns(flow), _compute_live_side(...)
    }
    class ShiftModule {
        __init__(term): sets parents and raw_parents
        key: parents and sources, joined by +
        order
        forward(feats): the shift
        post_init()
        zero_shift()
        regularizer() -> Tensor | None
        finalize(feats)
        score_columns(feats, dlds)
    }
    class InterceptModule {
        __init__(term, schema, n_params): intercept_module picks the class
        groups, ci_parents: the flat groups
        forward(feats, n): theta
        split_theta(feats, n): one part per network
        marginal_start(theta)
    }
    TermModule <|-- ShiftModule
    TermModule <|-- InterceptModule
    ShiftModule <|-- LinearShiftModule
    ShiftModule <|-- ComplexShiftModule
    ShiftModule <|-- VaryingCoefficientModule
    InterceptModule <|-- SimpleInterceptModule
    InterceptModule <|-- ComplexInterceptModule
    InterceptModule <|-- AdditiveInterceptModule
```

Each module builds its layers in a fixed order under fixed attribute names.
So the state-dict paths (`nodes.<n>.shifts.<key>.…`) and the seeded RNG stream
are stable. `tests/test_statedict_stability.py` pins them.

A new network needs no new term: a term takes any `nn.Module` class as
`net=` ([networks.md](networks.md)). A new term behavior is two classes, on
one of two paths. A shift is

- a `ShiftModule` subclass with `__init__(term, schema)`, which calls
  `super().__init__(term)` and builds the network from the parent schema.
  A term that reads sources sets `self.context = dict(term.context)`. The
  subclass defines `forward(feats)`;
- a `tramdag.Term` subclass with `name` and `module` as class attributes
  (`__init_subclass__` refuses one without). Its options are the keyword
  arguments of its `__init__`, assigned to `self` after
  `super().__init__(*parents)`; its rules are the checks after that, plus
  `check` and `edge_parents`. A term with a network takes `net` and the
  network keywords as `**net_kwargs`, and passes them to `super().__init__`.
  It then reads every parent through the network (`network_parents`),
  unless it overrides that. A term with
  `reads_sources = True` can name a source as a parent.

An intercept is an `InterceptModule` subclass with
`__init__(term, schema, n_params)` and `forward(feats, n)`, and a
`tramdag.Intercept` subclass that names it as `module`. The normalization
finds the intercept of a formula by `isinstance(term, Intercept)`.

The hooks of a term module read `feats`, the term's view of a batch.
`Node.term_inputs` builds it from two dicts. `values` holds the raw columns
of the batch. `reps` holds the network input of each parent
(`Node.encode_transform`) and the `encode` of each source. The batch assembly
(`fitting.assemble_inputs`) computes `reps` once per batch for all terms
of a node, and for all nodes in `fit_jointly` and in a query.
The view holds `reps` and the term's side columns. It also holds the raw
encoding of each of the term's `raw_parents`: the parent of an `LS` and the
treatment of a `VC`.

- `_gather_inputs(feats, parents)` gives `(x, sources)`: the joined parent
  network inputs, and one tensor per source.
- `finalize(feats)` runs after the `on_fit_end` callbacks, on the term's
  view of the training rows, without the sources.
- `score_columns(feats, dlds)` gives `{column: (n,) numpy array}`.
- A side column is a frame column beyond the parents and sources, such as
  the propensity of a centered `VC`. The attribute `side_columns` names
  them. Only a term with side columns gets the hooks called.
  `_check_side_columns(node_name, df)` refuses a bad training frame with a
  `ValueError`. `_compute_live_side` recomputes the columns in a query, from
  the columns that `_list_extra_columns` names.

## Node kinds

A spec holds two families of entries. The modelled nodes are
`ContinuousNode` and `OrdinalNode`. A source is a `SourceNode` with its
loader, a given input that the spec does not model
([networks.md](networks.md#sources)).

`CausalFlowDAG.__init__` resolves the written spec. For each term that names
a source as a parent, a copy of the term moves the source into its context
path, `net(x, *sources)`. The copy maps each source to its `SourceNode`, and
the batch assembly calls its `encode` on the column. So the nodes, the term
modules, the fits and the scores see the context path only. `flow.spec` keeps
the written form for `save`, the plot and equality. The topological order and
`to_matrix` leave out the sources. The constructor also gives each node its
`parent_nodes`, so the node reads each parent through the parent's
`encode_transform`.

A node kind is a `NodeSpec` subclass, plain data. It gives two things.

- `encode(x)`: the tensor of the batch values `x`. A continuous node gives
  one column, an ordinal node one-hot, and a source the checked output of
  its `load`. An `LS` and a `VC` treatment read this form. A network reads
  `Node.encode_transform`: the encoding through the node's
  `input_transform`.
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
- The inline DGP truths (`tests/conftest.py`) and the regex-pinned refusals.
- `experiments/ground_truth/*.json`: the CI-checked replications with
  wall-time tripwires. Centers move only with a documented reason.
