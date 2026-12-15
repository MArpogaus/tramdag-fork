"""API papercuts: constructor seeding, history and
version metadata through save/load, the init option.
"""

# %% imports ---------------------------------------------------------------------------
import copy

import numpy as np
import pandas as pd
import pytest
import torch

import tramdag as td
from tramdag import LS, CausalFlowDAG, ContinuousNode, Node, OrdinalNode


# %% private functions -----------------------------------------------------------------
def _spec():
    return {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(LS("x1")),
        "y": OrdinalNode(3, LS("x1")),
    }


# %% public functions ------------------------------------------------------------------
def test_constructor_seed_makes_init_reproducible():
    a = CausalFlowDAG(_spec(), seed=42)
    b = CausalFlowDAG(_spec(), seed=42)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(pa, pb)


def test_constructor_seed_differs_across_seeds():
    a = CausalFlowDAG(_spec(), seed=42)
    c = CausalFlowDAG(_spec(), seed=7)
    assert any(
        not torch.equal(pa, pc)
        for pa, pc in zip(a.parameters(), c.parameters(), strict=True)
    )


def test_no_seed_still_works():
    a, b = CausalFlowDAG(_spec()), CausalFlowDAG(_spec())
    assert any(
        not torch.equal(pa, pb)
        for pa, pb in zip(a.parameters(), b.parameters(), strict=True)
    )


def test_load_completes_a_history_without_some_keys(tmp_path):
    """A checkpoint whose histories lack keys still loads, reports and fits."""
    df = pd.DataFrame({"x1": np.random.default_rng(0).standard_normal(100)})
    flow = CausalFlowDAG({"x1": ContinuousNode()}, seed=0)
    p = tmp_path / "flow.pt"
    flow.save(p)
    ckpt = torch.load(p, weights_only=False)
    ckpt["history"] = {"x1": {"train": [1.0]}}
    torch.save(ckpt, p)
    loaded = CausalFlowDAG.load(p)
    loaded.fit(df, epochs=1, seed=0)
    assert len(loaded.history["train"]) == 2
    assert len(loaded.nodes["x1"].history["lr"]) == 1
    flow.nodes["x1"].save(p)
    ckpt = torch.load(p, weights_only=False)
    ckpt["history"] = {"train": [1.0]}
    torch.save(ckpt, p)
    node = Node.load(p)
    node.fit(df, epochs=1, seed=0)
    assert len(node.history["lr"]) == 1


def test_save_load_round_trips_history(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "x1": rng.standard_normal(200),
            "x2": rng.standard_normal(200),
            "y": rng.integers(0, 3, 200).astype(float),
        }
    )
    flow = CausalFlowDAG(_spec(), seed=0)
    flow.fit(df, epochs=12, seed=0)
    assert len(flow.history["train"]) == 12
    p = tmp_path / "flow.pt"
    flow.save(p)
    loaded = CausalFlowDAG.load(p)
    assert set(loaded.history) == {"train", "lr"}
    assert loaded.nodes["y"].history["lr"] == [{0: 0.01}] * 12
    assert loaded.nodes["y"].history == flow.nodes["y"].history
    assert len(loaded.history["train"]) == 12


def test_save_carries_version_metadata(tmp_path):
    flow = CausalFlowDAG(_spec(), seed=0)
    p = tmp_path / "flow.pt"
    flow.save(p)
    loaded = CausalFlowDAG.load(p)
    assert {"tramdag_version", "saved_at", "device"} <= set(loaded.meta)
    assert loaded.meta["tramdag_version"] == td.__version__
    assert loaded.meta["device"] == "cpu"


def test_load_requires_a_complete_checkpoint(tmp_path):
    flow = CausalFlowDAG(_spec(), seed=0)
    from tramdag.spec import spec_to_dict

    p = tmp_path / "partial.pt"
    torch.save({"spec": spec_to_dict(flow.spec), "state_dict": flow.state_dict()}, p)
    with pytest.raises(KeyError):
        CausalFlowDAG.load(p)


def test_ls_coefficients_skips_network_shifts():
    """A node mixing LS and CS terms gives only its linear-shift weights.

    A ComplexShift has no `.weight`, so the read-out must skip it rather
    than raise an AttributeError.
    """
    from tramdag import CS, LS, VC, CausalFlowDAG, ContinuousNode, OrdinalNode

    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(LS("x1")),
        "t": OrdinalNode(2, LS("x1")),
        "x3": ContinuousNode(LS("x1") + CS("x2") + VC("x2", t="t")),
    }
    coefficients = CausalFlowDAG(spec, seed=0).ls_coefficients()
    assert set(coefficients["x3"]) == {"x1"}
    assert set(coefficients["x2"]) == {"x1"}
    assert coefficients["x3"]["x1"].shape == (1,)


def test_ls_coefficients_omits_a_node_without_linear_shifts():
    from tramdag import CS, CausalFlowDAG, ContinuousNode

    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(CS("x1"))}
    assert CausalFlowDAG(spec, seed=0).ls_coefficients() == {}


def test_glorot_init_is_keras_dense_default(tmp_path):
    """``init="glorot"``: every linear layer gets glorot-uniform weights and a
    zero bias; the default stays torch's; a checkpoint carries the choice.
    """
    spec = {
        "x1": td.ContinuousNode(),
        "x2": td.ContinuousNode(td.CI("x1", units=[8])),
        "x3": td.ContinuousNode(td.CS("x1", units=[8]) + td.LS("x2")),
    }
    with pytest.raises(ValueError, match="init"):
        td.CausalFlowDAG(spec, init="he")
    flow = td.CausalFlowDAG(spec, seed=0, init="glorot")
    for m in flow.modules():
        if isinstance(m, torch.nn.Linear):
            bound = (6.0 / (m.in_features + m.out_features)) ** 0.5
            assert float(m.weight.abs().max()) <= bound
            assert m.bias is None or torch.equal(m.bias, torch.zeros_like(m.bias))
    vc_spec = {
        "x": td.ContinuousNode(),
        "t": td.OrdinalNode(2, td.LS("x")),
        "y": td.ContinuousNode(td.LS("x") + td.VC("x", t="t")),
    }
    head = td.CausalFlowDAG(vc_spec, seed=0, init="glorot").nodes["y"].shifts["t"]
    assert torch.equal(head.net[-1].weight, torch.zeros_like(head.net[-1].weight))
    normal = td.CausalFlowDAG(spec, seed=0, init="normal")
    weights = torch.cat(
        [m.weight.flatten() for m in normal.modules() if isinstance(m, torch.nn.Linear)]
    )
    assert 0.03 < float(weights.std()) < 0.07
    biases = torch.cat(
        [
            m.bias.flatten()
            for m in normal.modules()
            if isinstance(m, torch.nn.Linear) and m.bias is not None
        ]
    )
    assert biases.numel() > 0
    assert float(biases.abs().max()) < 0.3
    assert float(biases.abs().max()) > 0.0
    a = td.CausalFlowDAG(spec, seed=0).state_dict()
    b = td.CausalFlowDAG(spec, seed=0, init="torch").state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    flow.save(tmp_path / "g.pt")
    assert td.CausalFlowDAG.load(tmp_path / "g.pt").init == "glorot"


def test_batch_norm_is_opt_in_and_reaches_every_net(ls_chain):
    """``batch_norm=True`` inserts a BatchNorm1d per hidden layer, and only then."""
    from torch import nn

    from tramdag import CI, CS, VC, I, spec_from_dict, spec_to_dict

    spec = {
        "x1": ContinuousNode(),
        "x2": ContinuousNode(),
        "t": OrdinalNode(2, I()),
        "y": ContinuousNode(
            [
                CI("x1", units=[4], batch_norm=True),
                CS("x2", units=[4], batch_norm=True),
                VC("x1", t="t", units=[4], batch_norm=True),
            ]
        ),
    }
    flow = CausalFlowDAG(spec, seed=0)
    norms = [m for m in flow.nodes["y"].modules() if isinstance(m, nn.BatchNorm1d)]
    assert len(norms) == 3
    assert spec_from_dict(spec_to_dict(spec)) == spec

    plain = CausalFlowDAG({**spec, "y": ContinuousNode(CS("x2", units=[4]))}, seed=0)
    assert not [m for m in plain.modules() if isinstance(m, nn.BatchNorm1d)]

    df = ls_chain["draw"](200, 0)[["x1", "x2"]]
    df["t"] = (df["x1"] > 0).astype(int)
    df["y"] = df["x1"] * 0.5 + df["x2"]
    flow.fit(df, epochs=3, batch_size=100, learning_rate=1e-2, seed=0)
    assert np.isfinite(flow.log_prob(df)).all()


def test_log_prob_takes_a_node_subset(ls_chain):
    """``nodes=`` sums a subset exactly: the parts add up to the joint."""
    df = ls_chain["draw"](300, 0)[["x1", "x2"]]
    flow = CausalFlowDAG(
        {"x1": td.ContinuousNode(), "x2": td.ContinuousNode(LS("x1"))}, seed=0
    )
    flow.fit(df, epochs=3, batch_size=150, learning_rate=1e-2, seed=0)
    parts = [flow.log_prob(df, nodes=[name]) for name in ("x1", "x2")]
    np.testing.assert_allclose(
        parts[0] + parts[1], flow.log_prob(df), rtol=1.3e-6, atol=1e-5
    )
    assert float(-parts[1].mean()) == pytest.approx(flow.nll(df)["x2"], abs=1e-5)


def test_batch_norm_survives_a_trailing_batch_of_one(ls_chain):
    """`n % batch_size == 1` never hands BatchNorm1d a single row."""
    from tramdag import CS

    df = ls_chain["draw"](101, 0)[["x1", "x2"]]
    flow = CausalFlowDAG(
        {
            "x1": td.ContinuousNode(),
            "x2": td.ContinuousNode(CS("x1", units=[4], batch_norm=True)),
        },
        seed=0,
    )
    flow.fit(df, epochs=2, batch_size=100, learning_rate=1e-2, seed=0)
    assert np.isfinite(flow.log_prob(df)).all()


def test_log_prob_names_an_unknown_node_and_refuses_an_empty_list(ls_chain):
    df = ls_chain["draw"](50, 0)[["x1", "x2"]]
    flow = CausalFlowDAG(
        {"x1": td.ContinuousNode(), "x2": td.ContinuousNode(LS("x1"))}, seed=0
    )
    flow._calibrate(df)
    with pytest.raises(KeyError, match="unknown node 'nope'"):
        flow.log_prob(df, nodes=["nope"])
    with pytest.raises(ValueError, match="sums nothing"):
        flow.log_prob(df, nodes=[])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_fit_refuses_a_non_finite_continuous_column(ls_chain, bad):
    df = ls_chain["draw"](50, 0)[["x1", "x2"]]
    df.loc[3, "x1"] = bad
    flow = CausalFlowDAG(
        {"x1": td.ContinuousNode(), "x2": td.ContinuousNode(LS("x1"))}, seed=0
    )
    with pytest.raises(ValueError, match="column 'x1'"):
        flow.fit(df, epochs=1)


def test_pmf_and_density_name_an_unknown_do_node(ls_chain):
    df = ls_chain["draw"](50, 0)[["x1", "x2"]]
    df["y"] = np.arange(50) % 3
    flow = CausalFlowDAG(_spec(), seed=0)
    flow._calibrate(df)
    with pytest.raises(KeyError, match="unknown node 'zz'"):
        flow.pmf(df, "y", do={"zz": 0.0})
    with pytest.raises(KeyError, match="unknown node 'zz'"):
        flow.density(df, "x2", np.linspace(-1, 1, 5), do={"zz": 0.0})


def test_pmf_and_density_refuse_a_do_key_that_is_not_a_parent(ls_chain):
    df = ls_chain["draw"](50, 0)[["x1", "x2"]]
    df["y"] = np.arange(50) % 3
    flow = CausalFlowDAG(_spec(), seed=0)
    flow._calibrate(df)
    with pytest.raises(ValueError, match="do key 'x2' is not a parent of node 'y'"):
        flow.pmf(df, "y", do={"x2": 0.0})
    with pytest.raises(ValueError, match="do key 'x2' is not a parent of node 'x1'"):
        flow.density(df, "x1", np.linspace(-1, 1, 5), do={"x2": 0.0})
    assert len(flow.pmf(df, "y", do={"x1": 0.0})) == 50
    with pytest.raises(ValueError, match=r"its parents are \['x1'\]$"):
        flow.pmf(df, "y", do={"x2": 0.0})


def test_public_names_import_from_package():
    from tramdag import (  # noqa: F401
        Callback,
        EarlyStopping,
        plot_marginals,
        plot_training,
        plot_varying_coefficients,
    )

    assert "Callback" in td.__all__
    for name in ("node_parents", "validate_and_sort"):
        assert not hasattr(td, name)
        assert name not in td.__all__


def test_device_follows_a_move_of_the_flow():
    flow = CausalFlowDAG(_spec(), seed=0)
    assert flow.device == torch.device("cpu")
    assert copy.deepcopy(flow).to("meta").device == torch.device("meta")


def test_load_leaves_the_global_rng_alone(tmp_path):
    flow = CausalFlowDAG(_spec(), seed=0)
    flow.save(tmp_path / "flow.pt")
    flow.nodes["x2"].save(tmp_path / "node.pt")
    for load, path in ((CausalFlowDAG.load, "flow.pt"), (Node.load, "node.pt")):
        before = torch.get_rng_state()
        load(tmp_path / path)
        assert torch.equal(torch.get_rng_state(), before)


def test_flow_keeps_its_own_copy_of_the_spec(tmp_path):
    spec = _spec()
    flow = CausalFlowDAG(spec, seed=0)
    spec["y"] = OrdinalNode(5, LS("x1"))
    assert flow.spec["y"].levels == 3
    flow.save(tmp_path / "flow.pt")
    assert CausalFlowDAG.load(tmp_path / "flow.pt").spec["y"].levels == 3


def test_log_prob_gives_a_numpy_vector(ls_chain):
    df = ls_chain["draw"](60, 0)[["x1", "x2"]]
    flow = CausalFlowDAG(
        {"x1": td.ContinuousNode(), "x2": td.ContinuousNode(LS("x1"))}, seed=0
    )
    flow._calibrate(df)
    lp = flow.log_prob(df)
    assert isinstance(lp, np.ndarray)
    assert lp.shape == (60,)
