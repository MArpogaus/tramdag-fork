"""The ordinal encoding contract: one-hot parents, level indices, identifiability.

An ordinal parent enters every shift and every intercept net as a full
``levels``-wide one-hot, the encoding of the original TRAM-DAG
implementation. Three consequences are pinned here:

- the values must be level indices ``0..levels-1``, at *every* entry point —
  1.5 is refused at training and at inference alike;
- the full one-hot plus a node intercept is over-complete by exactly one
  parameter per ordinal ``LS`` parent, so only the level *differences* are
  identified (`design_matrix(drop_first=True)` and `w[k] - w[0]` are the two
  ways to read them);
- the numeric level itself is never a feature, so the fit is nominal in the
  parent, not linear in its level.
"""

# %% imports ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from tramdag import CS, LS, CausalFlowDAG, ContinuousNode, I, Node, OrdinalNode
from tramdag.spec import spec_from_dict, spec_to_dict
from tramdag.transforms import OrdinalCutpoints


# %% private functions -----------------------------------------------------------------
def _ordinal_parent_frame(n=3000, seed=0):
    """A 4-level ordinal root with a linear-in-level effect on a continuous child."""
    rng = np.random.default_rng(seed)
    level = rng.integers(0, 4, n)
    df = pd.DataFrame(
        {"p": level.astype(float), "y": 0.7 * level + rng.logistic(size=n)}
    )
    spec = {"p": OrdinalNode(4), "y": ContinuousNode(I() + LS("p"))}
    return spec, df


# %% private classes -------------------------------------------------------------------
class ThermometerOrdinal(OrdinalNode):
    """An ordinal node coded cumulatively: column k is ``x > k``."""

    def encode(self, x):
        """Give column k as the indicator ``x > k``."""
        steps = torch.arange(self.levels - 1, dtype=x.dtype, device=x.device)
        return (x.view(-1, 1) > steps).to(x.dtype)


class Quadratic(ContinuousNode):
    """A continuous node read as two columns: x and x squared."""

    def encode(self, x):
        """Give the columns ``x`` and ``x**2``."""
        return torch.stack([x, x**2], dim=1)


# %% public functions ------------------------------------------------------------------
def test_one_hot_ls_weights_are_identified_only_up_to_a_constant():
    """Three seeds reach the same NLL with weights that differ by a constant.

    The one-hot columns sum to 1 in every row, so adding c to all of a
    parent's weights and subtracting it from the child's intercept leaves the
    likelihood untouched. Only ``w[k] - w[0]`` is an estimate.
    """
    spec, df = _ordinal_parent_frame()
    fits = []
    for seed in (0, 1, 2):
        flow = CausalFlowDAG(spec, seed=seed)
        flow.fit_classical(df)
        weights = flow.ls_coefficients()["y"]["p"]
        fits.append((weights, float(sum(flow.nll(df).values()))))

    nlls = [nll for _, nll in fits]
    assert max(nlls) - min(nlls) < 1e-4

    first = fits[0][0]
    assert not all(np.allclose(w, first) for w, _ in fits[1:])
    for weights, _ in fits[1:]:
        np.testing.assert_allclose(
            weights - weights.mean(), first - first.mean(), atol=1e-3
        )

    steps = -np.diff(first)
    np.testing.assert_allclose(steps, 0.7, atol=0.1)


def test_design_matrix_drops_the_flat_direction():
    """``drop_first`` removes exactly one column per ordinal parent."""
    spec, df = _ordinal_parent_frame(n=50)
    flow = CausalFlowDAG(spec, seed=0)
    flow._calibrate(df)
    full = flow.design_matrix(df, "y")
    reduced = flow.design_matrix(df, "y", drop_first=True)
    assert list(full.columns) == [f"p[{k}]" for k in range(4)]
    assert list(reduced.columns) == [f"p[{k}]" for k in range(1, 4)]
    assert (full.sum(axis=1) == 1).all()


@pytest.mark.parametrize("bad", [1.5, 9.0, -1.0])
def test_a_non_level_ordinal_value_is_refused_at_every_entry_point(bad):
    """1.5, 9 and -1 are refused by name, never truncated to a level."""
    spec, df = _ordinal_parent_frame(n=200)
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=2, batch_size=200, learning_rate=1e-2, seed=0)

    off = df.assign(p=bad)
    for call in (flow.log_prob, flow.abduct, lambda d: flow.nll(d)):
        with pytest.raises(ValueError, match=r"level indices 0\.\.3"):
            call(off)
    with pytest.raises(ValueError, match=r"level indices 0\.\.3"):
        flow.sample(10, do={"p": bad})

    assert len(flow.sample(10, do={"p": 2})) == 10


def test_a_latent_frame_skips_the_level_check():
    """``sample(u=...)`` carries node-named columns of real latents."""
    spec, df = _ordinal_parent_frame(n=200)
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=2, batch_size=200, learning_rate=1e-2, seed=0)
    u = flow.abduct(df, seed=0)
    assert not np.allclose(u["p"], np.round(u["p"]))
    back = flow.sample(u=u)
    np.testing.assert_array_equal(back["p"].to_numpy(), df["p"].to_numpy())


@pytest.mark.parametrize("dtype", ["int64", "Int64", "category", "object"])
def test_a_level_column_of_any_numeric_dtype_reads_the_same(dtype):
    """A frame built row by row or read as mixed CSV holds ``object`` levels."""
    spec, df = _ordinal_parent_frame(n=200)
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=2, batch_size=200, learning_rate=1e-2, seed=0)
    other = df.assign(p=df["p"].astype("int64").astype(dtype))
    assert flow.nll(other) == flow.nll(df)


def test_a_custom_ordinal_encoding_reaches_ls_networks_and_the_wire_form():
    """A subclass that overrides ``encode`` sizes and feeds every reader,
    and the wire form names it by its import path.
    """
    _, df = _ordinal_parent_frame(n=400)
    df["z"] = df["y"]
    spec = {
        "p": ThermometerOrdinal(4),
        "y": ContinuousNode(I() + LS("p")),
        "z": ContinuousNode(I() + CS("p", units=(4,))),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=1, batch_size=128, seed=0)
    assert flow.nodes["y"].shifts["p"].weight.shape == (3,)
    levels = torch.tensor([0.0, 1.0, 3.0])
    assert flow.nodes["z"].schema["p"].encode(levels).tolist() == [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
    ]
    wire = yaml.safe_load(yaml.dump(spec_to_dict(spec)))
    assert wire["p"]["node"] == "test_ordinal_encoding.ThermometerOrdinal"
    assert spec_from_dict(wire, strict=True) == spec


def test_the_design_matrix_names_one_column_per_encoding_column():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=50)})
    df["y"] = df["x"] ** 2 + rng.logistic(size=50)
    spec = {"x": Quadratic(), "y": ContinuousNode(I() + LS("x"))}
    flow = CausalFlowDAG(spec, seed=0)
    design = flow.design_matrix(df, "y")
    assert design.columns.tolist() == ["x[0]", "x[1]"]
    np.testing.assert_allclose(design["x[1]"], df["x"] ** 2, rtol=1e-6)


def test_a_lone_node_reads_an_ordinal_parent_one_hot_into_its_network():
    """Without a flow the node encodes its parent through the parent's spec."""
    _, df = _ordinal_parent_frame(n=200)
    node = Node("y", ContinuousNode(I() + CS("p", units=(4,))), {"p": OrdinalNode(4)})
    node.fit(df, epochs=1, batch_size=100, seed=0)
    one_hot = node._map_parent_encode_transforms()["p"](torch.tensor([0.0, 3.0]))
    assert one_hot.tolist() == [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def test_the_ordinal_start_keeps_a_cutpoint_for_an_unseen_top_level():
    theta = OrdinalCutpoints(4).marginal_init_theta(np.array([0, 1, 1, 2]))
    assert theta.shape == (3,)
