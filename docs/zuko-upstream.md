# Upstream candidates for zuko

This document lists what tramdag works around in
[zuko](https://zuko.readthedocs.io/stable/). The list ranks them by
value against effort, as candidate upstream PRs or issues. tramdag uses zuko
in one place only. It uses these three transforms from `zuko.transforms`:

- `BernsteinTransform`
- `MonotonicRQSTransform`
- `MonotonicAffineTransform`

The three wrappers in `src/tramdag/transforms.py` hold them. The flow
machinery, the base distribution and the DAG structure are tramdag's own. The
suggested order of attack is 4 → 1 → 3 → 2 → 5.

## 1. Analytic `call_and_ladj` for `BernsteinTransform`

`BernsteinTransform` inherits `MonotonicTransform.call_and_ladj`. That method
gets the Jacobian by `torch.autograd.grad` in the forward pass. It therefore
roughly doubles the training graph.

It also keeps the per-node loss out of `torch.compile`: autograd in the
forward pass gives a double backward, which `aot_autograd` does not support.

The derivative has a closed form: `f'(x) = order·Δθ` against the order−1 basis.
zuko already computes it in `_offset_and_slope` for the tail slopes. An
override is therefore small and needs no API change.
`MonotonicRQSTransform` already has such an override. The override removes
the autograd call from the forward pass and makes the loss compilable.

## 2. Learnable/linear tails for `MonotonicRQSTransform`

zuko pads the knot derivatives with `exp(0)=1`. It extrapolates as the
identity outside `[-B, B]`. Therefore the tail slope stays fixed at 1 for
every θ, while the 5 % tails of the data sit beyond the pre-scaling range.

Upstream, zuko can accept boundary derivatives of shape `(*, K+1)`, or it can
take an opt-in `tails="linear"`. Identity tails are deliberate in the NSF
design, so the change must stay backward-compatible.

## 3. Public inverse of `_constrain_theta`

`Bernstein.marginal_init_theta` inverts zuko's *private* `_constrain_theta`
(cumsum-of-softplus) in closed form. It hard-codes two internal details of
that function:

- the `log(2)·n/2` centering
- the tying of the first two and the last two diffs

Any upstream reparametrization therefore breaks the marginal start silently.
A public `unconstrain_theta(theta)` that takes the target control points is
small upstream. It removes the coupling to these private details. The
framing is "identity/linear initialization support", a standard flow trick.

## 4. Docstring fix: the Bernstein θ-shape off-by-one

zuko's docstring says that θ has shape `(*, M-2)` for a degree-M polynomial.
`n` unconstrained coefficients become `n+2` control points, which is degree
`n+1`. The correct claim is therefore `(*, M-1)`. The paper's
`len_theta=20` is order 19, not order 21.

## 5. `Logistic` in `zuko.distributions`

Neither zuko nor torch ships a Logistic distribution. tramdag therefore
hand-rolls it as the functions `logistic_log_prob`, `sample_logistic` and
`logistic_icdf`. Logistic latents are standard in TRAM-DAGs and in discrete
flows, and zuko has a precedent in `GeneralizedNormal`. But zuko can point at
`TransformedUniform(SigmoidTransform().inv)` instead. tramdag keeps its
`_U_EPS` clamp locally in both cases. This candidate has the lowest value of
the five.

## Anti-candidates (look upstreamable, are not)

- **Quantile pre-scaling and `_ScaledUT`**: this is a modeling choice. zuko's
  `ComposedTransform` with `MonotonicAffineTransform` already composes it.
- **The ordinal ordered-logit transform and log-space `OrdinalCutpoints.log_prob`**:
  this transform is not a bijection. It stays outside zuko's flow scope. It is
  torch.distributions material, if anywhere.
- **LS, CS, CI and VC terms, the marginal-start policy, propensity centering
  and scores**: these are TRAM-DAG semantics. zuko's `MaskedMLP` already
  supports arbitrary adjacency. tramdag does not use it, because it needs
  per-term interpretability.
- **The spline `slope` knob and the Bernstein `eps` knob**: zuko already
  exposes both upstream.
