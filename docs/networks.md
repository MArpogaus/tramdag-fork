# Term networks

The terms `CI`, `CS` and `VC` each read their inputs through a network. This
guide holds the contract of such a network and the options that build it.
[model.md](model.md) holds the terms and what they mean.

## 1. The network contract

- **The class.** `net=` takes an `nn.Module` class or its import path, by
  default [`MLP`][tramdag.networks.MLP]. The spec holds the class, a
  checkpoint and a YAML file its path. An instance, a function or a class
  that is not an `nn.Module` raises a `TypeError`. A path that does not
  import raises a `ValueError` that names the import error. The class must
  import from its written path, so define it at module level in an
  importable module ([`spec_to_dict`][tramdag.spec.spec_to_dict]).
- **The build.** tramdag builds the network as
  `net(n_in, n_out, **net_kwargs)`, when it builds the node and again when
  it loads a checkpoint. `n_in` is the width of the term's network inputs.
  `n_out` is 1 for a `CS` and for the head of a `VC`. For an intercept it is
  the parameter count of the node's transform.
- **The call.** tramdag calls the network with one tensor `x` of shape
  `(n, n_in)`, in the dtype of the model. The network returns `(n, n_out)`.
  Any other shape raises a `ValueError` that names the term.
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

## 2. `net_kwargs`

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
