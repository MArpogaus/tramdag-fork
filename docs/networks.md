# Term networks

The terms `CI`, `CS` and `VC` each read their inputs through a network. This
guide holds the contract of such a network and the options that build it.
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

## Input transforms

- **Two forms.** The plain form of `input_transform=` applies one transform
  to every continuous network input of the term
  ([model.md](model.md#the-three-knobs-on-a-term)). The mapping form names
  one transform per input, as a mapping from input name to transform. An
  input that the mapping does not name stays raw. A key that is not a
  network input of the term raises a `ValueError` at construction.
- **Ordinal inputs.** An ordinal parent enters one-hot and takes no
  transform. The mapping ignores its key, as the plain form ignores it.
- **The statistics.** The first fit freezes the statistics of each input
  from the training rows. The scaling warning names every continuous parent
  that a network reads raw, also one that a mapping skips.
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
