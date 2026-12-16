"""Sources: given inputs outside the DAG that a term network reads.

The truth is a twin flow: a source ``c`` whose ``load`` gives the column
itself, read by a bias-free linear user network, is the root node ``c`` read
by ``LS("c")``, once the weights agree. Every query of the outcome node must
then give the same numbers.
"""

# %% imports ---------------------------------------------------------------------------
import copy
import math
import multiprocessing
import os
import pickle
import re
import time
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch import nn

from tramdag import (
    CI,
    CNN,
    CS,
    LS,
    MLP,
    VC,
    CausalFlowDAG,
    ContinuousNode,
    I,
    Node,
    OrdinalNode,
    SourceNode,
    load_npy,
    plot_marginals,
)
from tramdag.fitting import _make_batch_loader
from tramdag.modules import ShiftModule
from tramdag.spec import Term, spec_from_dict, spec_to_dict, validate_and_sort

# %% global variables ------------------------------------------------------------------
CALLS = []

LIMIT = {"ids": math.inf}

FITS = {
    "fit": lambda f, df: f.fit(df, epochs=3, batch_size=100, seed=0),
    "fit_jointly": lambda f, df: f.fit_jointly(df, epochs=3, batch_size=100, seed=0),
    "node.fit": lambda f, df: f.nodes["y"].fit(df, epochs=3, batch_size=100, seed=0),
}


# %% private functions -----------------------------------------------------------------
def _frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    c = rng.integers(0, 5, size=n).astype(float)
    y = 0.5 * x + 0.8 * c + rng.logistic(size=n) / 2
    return pd.DataFrame({"x": x, "c": c, "y": y}, index=range(500, 500 + n))


def _twins():
    src = {
        "c": SourceNode(_column),
        "x": ContinuousNode(),
        "y": ContinuousNode(LS("x") + CS("c", net=_CtxLinear)),
    }
    node = {
        "x": ContinuousNode(),
        "c": ContinuousNode(),
        "y": ContinuousNode(LS("x") + LS("c")),
    }
    return CausalFlowDAG(src, seed=0), CausalFlowDAG(node, seed=0)


def _copy_weights(src, node):
    state = {
        k.replace("shifts.c.fc", "shifts.c.net.fc"): v
        for k, v in node.nodes["y"].state_dict().items()
    }
    src.nodes["y"].load_state_dict(src.nodes["y"].state_dict() | state)


def _tensors(df, cols):
    return {c: torch.tensor(df[c].to_numpy(), dtype=torch.float32) for c in cols}


def _column(ids):
    return ids


def _square(ids):
    return ids.view(-1, 1, 1).expand(-1, 2, 2)


def _count(ids):
    CALLS.append(len(ids))
    return ids


def _times(factor, ids):
    return ids * factor


def _slow(ids):
    time.sleep(0.1)
    return ids


def _timed_fit(fit, num_workers):
    spec = {
        "c": SourceNode(_slow),
        "x": ContinuousNode(),
        "y": ContinuousNode(LS("x") + CS("c", net=_CtxLinear)),
    }
    flow = CausalFlowDAG(spec, seed=0)
    start = time.perf_counter()
    getattr(flow, fit)(
        _frame(400), epochs=1, batch_size=50, seed=0, num_workers=num_workers
    )
    return time.perf_counter() - start, flow.state_dict()


def _record(path, ids):
    with path.open("a") as f:
        f.write(f"{os.getpid()} {torch.rand(1).item()!r}\n")
    return ids


def _recorded_fit(path, seed):
    spec = {
        "c": SourceNode(partial(_record, path)),
        "x": ContinuousNode(),
        "y": ContinuousNode(LS("x") + CS("c", net=_CtxLinear)),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit_jointly(_frame(200), epochs=3, batch_size=50, seed=seed, num_workers=2)
    return [line.split() for line in path.read_text().splitlines()]


def _at_most(ids):
    if len(ids) > LIMIT["ids"]:
        raise RuntimeError(f"asked for {len(ids)} IDs at once")
    return ids


def _chunk_frame(n=300, seed=3):
    rng = np.random.default_rng(seed)
    c = rng.integers(0, 5, size=n).astype(float)
    x = rng.normal(size=n)
    t = (rng.logistic(size=n) < c - 2).astype(int)
    y = x + t * (1 + x) + 0.3 * c + rng.logistic(size=n)
    z = np.digitize(c + rng.logistic(size=n), [1.5, 3.5])
    return pd.DataFrame({"c": c, "x": x, "t": t, "y": y, "z": z, "e": 0.5})


def _chunk_flow():
    spec = {
        "c": SourceNode(_at_most),
        "x": ContinuousNode(),
        "t": OrdinalNode(2, CS("c", net=_CtxLinear)),
        "y": ContinuousNode(
            I("x", "c", net=_CatMLP) + VC("x", t="t", propensity="e", units=(4,))
        ),
        "z": OrdinalNode(3, CS("c", net=_CtxLinear) + LS("x")),
    }
    return CausalFlowDAG(spec, seed=0)


def _run_queries(flow, df, batch_size):
    kw = {"batch_size": batch_size}
    grid = np.linspace(-2.0, 2.0, 7)
    return {
        "log_prob": flow.log_prob(df, **kw),
        "nll": flow.nll(df, **kw),
        "node.nll": flow.nodes["z"].nll(df, **kw),
        "sample": flow.sample(seed=1, sources=df, **kw),
        "abduct": flow.abduct(df, seed=2, **kw),
        "pmf": flow.pmf(df, "z", **kw),
        "density": flow.density(df, "y", grid, **kw),
        "vc": flow.varying_coefficients(df, "y", **kw),
        "ic": flow.intercept_contributions(df, "y", **kw),
        "scores": flow.scores(df, "y", **kw),
        "scan": flow.effect_modifier_scan(df, "y", t="t", candidates=["x"], **kw),
    }


# %% public functions ------------------------------------------------------------------
@pytest.mark.parametrize("fit", list(FITS))
def test_a_source_twin_matches_the_root_node_with_ls(fit):
    """Every query of ``y`` agrees between the twins, after each fit path."""
    df = _frame()
    src, node = _twins()
    FITS[fit](src, df)
    FITS[fit](node, df)
    _copy_weights(src, node)
    assert np.array_equal(src.log_prob(df, nodes=["y"]), node.log_prob(df, nodes=["y"]))
    assert src.nll(df)["y"] == node.nll(df)["y"]
    u_src, u_node = src.abduct(df), node.abduct(df)
    pd.testing.assert_series_equal(u_src["y"], u_node["y"])
    grid = np.linspace(-2, 2, 5)
    assert np.array_equal(src.density(df, "y", grid), node.density(df, "y", grid))
    cf_src = src.sample(u=u_src, do={"x": 1.0}, sources=df)
    cf_node = node.sample(u=u_node, do={"x": 1.0})
    np.testing.assert_allclose(cf_src["y"], cf_node["y"], atol=1e-4)
    pd.testing.assert_series_equal(src.scores(df, "y")["x"], node.scores(df, "y")["x"])
    scan = {"t": "x", "candidates": ["c"]}
    pd.testing.assert_frame_equal(
        src.effect_modifier_scan(df, "y", **scan),
        node.effect_modifier_scan(df, "y", **scan),
    )


def test_a_source_ci_twin_matches_the_root_node_with_ci():
    """``CI("c")`` on a source with a network that joins ``x`` and the source
    gives the theta, the likelihood and the contributions of ``CI("c")`` on a
    root node.
    """
    df = _frame(60)
    src = CausalFlowDAG(
        {"c": SourceNode(_column), "y": OrdinalNode(3, CI("c", net=_CatMLP))}, seed=0
    )
    node = CausalFlowDAG(
        {
            "c": ContinuousNode(),
            "y": OrdinalNode(3, CI("c", units=(4,))),
        },
        seed=0,
    )
    state = {
        k.replace("net.", "net.mlp."): v
        for k, v in node.nodes["y"].state_dict().items()
    }
    src.nodes["y"].load_state_dict(src.nodes["y"].state_dict() | state)
    df = df.assign(y=np.arange(60) % 3)
    assert np.array_equal(src.log_prob(df, nodes=["y"]), node.log_prob(df, nodes=["y"]))
    a = src.intercept_contributions(df, "y")
    b = node.intercept_contributions(df, "y")
    assert np.array_equal(a["baseline"], b["baseline"])
    assert np.array_equal(a["contributions"]["c"], b["contributions"]["c"])


@pytest.mark.parametrize("fit", ["fit", "fit_jointly"])
def test_a_fit_with_validation_and_every_query_run_in_chunks(fit):
    """A loader that refuses more than 50 IDs at once passes a fit with
    validation and every query in chunks of 50 rows. The chunks give the
    results of one chunk, up to the float32 rounding of a matrix product,
    which depends on its row count; the seeded draws are the same.
    """
    df = _chunk_frame()
    flow = _chunk_flow()
    LIMIT["ids"] = 50
    try:
        getattr(flow, fit)(
            df, epochs=2, batch_size=50, validation_data=df.iloc[:120], seed=0
        )
        chunked = _run_queries(flow, df, 50)
    finally:
        LIMIT["ids"] = math.inf
    whole = _run_queries(flow, df, None)
    for key in ("log_prob", "pmf", "density", "vc"):
        np.testing.assert_allclose(chunked[key], whole[key], rtol=1e-6, atol=1e-6)
    assert chunked["nll"] == pytest.approx(whole["nll"], rel=1e-6)
    assert chunked["node.nll"] == pytest.approx(whole["node.nll"], rel=1e-6)
    for key in ("sample", "abduct", "scores", "scan"):
        pd.testing.assert_frame_equal(chunked[key], whole[key], rtol=1e-5)
    pairs = [(chunked["ic"]["baseline"], whole["ic"]["baseline"])]
    pairs += [
        (chunked["ic"]["contributions"][k], v)
        for k, v in whole["ic"]["contributions"].items()
    ]
    for got, want in pairs:
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    assert len(flow.nodes["y"].history["val"]) == 2


@pytest.mark.skipif(
    multiprocessing.get_start_method() != "fork",
    reason="a spawned worker starts a new interpreter; the timing needs fork",
)
@pytest.mark.parametrize("fit", ["fit", "fit_jointly"])
def test_loading_workers_shorten_an_epoch_and_keep_the_weights(fit):
    """Eight batches of a loader that sleeps 0.1 s each: two loading processes
    shorten the epoch, and the weights stay those of the fit that loads alone.
    A first fit with workers pays the start of the worker machinery untimed.
    """
    _timed_fit(fit, 2)
    workers, weights_workers = _timed_fit(fit, 2)
    alone, weights = _timed_fit(fit, 0)
    assert workers < 0.75 * alone
    for k, v in weights.items():
        assert torch.equal(v, weights_workers[k]), k


def test_loading_workers_need_one_fit_process():
    flow, _ = _twins()
    with pytest.raises(ValueError, match=r"n_jobs=2.*num_workers=2"):
        flow.fit(_frame(), epochs=1, n_jobs=2, num_workers=2)


def test_the_source_loader_draws_nothing_from_the_global_rng():
    """The ``DataLoader`` of a fit keeps torch's global stream, which seeds
    the dropout of a fit.
    """
    values = {"c": torch.arange(10.0)}
    loader = _make_batch_loader(values, {"c": SourceNode(_column)}, 5, 0, 0)
    torch.manual_seed(0)
    state = torch.get_rng_state()
    list(loader)
    assert torch.equal(torch.get_rng_state(), state)


def test_loading_workers_start_once_and_draw_by_the_seed(tmp_path):
    """Two loading processes serve all three epochs of a fit. A random
    ``load`` draws anew in each epoch, and the same ``seed`` repeats its
    draws.
    """
    first = _recorded_fit(tmp_path / "a", seed=1)
    again = _recorded_fit(tmp_path / "b", seed=1)
    other = _recorded_fit(tmp_path / "c", seed=2)
    assert len(first) == 12
    assert len({pid for pid, _ in first}) == 2
    draws = sorted(d for _, d in first)
    assert len(set(draws)) == 12
    assert draws == sorted(d for _, d in again)
    assert draws != sorted(d for _, d in other)


def test_plot_marginals_samples_in_chunks():
    df = _chunk_frame()
    flow = _chunk_flow()
    flow.fit(df, epochs=1, batch_size=50, seed=0)
    LIMIT["ids"] = 50
    try:
        axes = plot_marginals(flow, df, seed=0, batch_size=50)
    finally:
        LIMIT["ids"] = math.inf
    assert [a.get_title() for a in axes.ravel()[:4]] == flow.order
    plt.close("all")


def test_a_source_read_by_two_nodes_loads_once_per_batch():
    """A joint fit and a query load a source once per batch for all readers;
    a per-node fit loads it once per batch of each reading node.
    """
    df = _frame().assign(z=lambda d: d["c"] + d["x"])
    spec = {
        "c": SourceNode(_count),
        "x": ContinuousNode(),
        "y": ContinuousNode(LS("x") + CS("c", net=_CtxLinear)),
        "z": ContinuousNode(CS("c", net=_CtxLinear)),
    }
    flow = CausalFlowDAG(spec, seed=0)
    CALLS.clear()
    flow.fit_jointly(df, epochs=2, batch_size=100, seed=0)
    assert CALLS == [100] * 6
    CALLS.clear()
    flow.fit(df, epochs=1, batch_size=100, seed=0)
    assert CALLS == [100] * 6
    for query in (
        lambda: flow.log_prob(df),
        lambda: flow.nll(df),
        lambda: flow.abduct(df),
        lambda: flow.sample(sources=df),
    ):
        CALLS.clear()
        query()
        assert CALLS == [300]


def test_a_source_only_term_gets_x_of_width_zero():
    df = _frame(20)
    spec = {"c": SourceNode(_column), "y": ContinuousNode(CS("c", net=_Shapes))}
    flow = CausalFlowDAG(spec, seed=0)
    flow.log_prob(df)
    assert flow.nodes["y"].shifts["c"].net.seen == [((20, 0), [(20, 1)])]


def test_a_source_of_any_shape_reaches_the_network():
    df = _frame(20)
    spec = {"c": SourceNode(_square), "y": ContinuousNode(CS("c", net=_Shapes))}
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=1, batch_size=20, seed=0)
    assert flow.nodes["y"].shifts["c"].net.seen[-1] == ((20, 0), [(20, 2, 2)])


def test_sample_with_sources_reproduces_and_keeps_the_rows():
    """``sample(u=abduct(df), sources=df)`` gives back the node columns of
    ``df``, under ``df``'s index; a new frame gives one draw per row.
    """
    df = _frame()
    flow, _ = _twins()
    flow.fit(df, epochs=2, batch_size=100, seed=0)
    back = flow.sample(u=flow.abduct(df), sources=df)
    assert list(back.columns) == ["x", "y"]
    np.testing.assert_allclose(back.to_numpy(), df[["x", "y"]].to_numpy(), atol=1e-3)
    new = flow.sample(seed=0, sources=df.iloc[:7])
    assert new.index.equals(df.index[:7])
    assert flow.sample(3, seed=0, sources=df.iloc[:7]).shape == (7, 2)
    with pytest.raises(ValueError, match="the index of sources must equal"):
        flow.sample(u=flow.abduct(df), sources=df.iloc[::-1])
    with pytest.raises(ValueError, match=r"sources \['c'\]; pass sample"):
        flow.sample(5)
    axes = plot_marginals(flow, df, seed=0)
    assert [a.get_title() for a in axes.ravel()[:2]] == ["x", "y"]
    plt.close("all")


def test_a_missing_source_column_raises_by_name():
    df = _frame()
    flow, _ = _twins()
    lacks = r"the data frame lacks the column\(s\) \['c'\]"
    with pytest.raises(KeyError, match=lacks):
        flow.fit(df.drop(columns="c"), epochs=1)
    flow.fit(df, epochs=1, batch_size=100, seed=0)
    with pytest.raises(KeyError, match=lacks):
        flow.log_prob(df.drop(columns="c"))
    with pytest.raises(KeyError, match=lacks):
        flow.density(df.drop(columns="c"), "y", [0.0])
    with pytest.raises(KeyError, match=lacks):
        flow.sample(sources=df.drop(columns="c"))
    assert flow.sources == {"c": SourceNode(_column)}
    assert flow.nodes["y"].context == ("c",)


def test_do_on_a_source_raises_with_the_sources_hint():
    df = _frame()
    flow, _ = _twins()
    with pytest.raises(ValueError, match=r"do cannot set the source 'c'.*sources"):
        flow.sample(do={"c": 1.0}, sources=df)
    with pytest.raises(ValueError, match=r"do cannot set the source 'c'.*sources"):
        flow.density(df, "y", [0.0], do={"c": 1.0})


@pytest.mark.parametrize(
    ("terms", "match"),
    [
        (
            lambda: LS("c"),
            r"LS cannot read the source 'c'; only a joint CI and a CS read",
        ),
        (lambda: LS("x") + VC("c", t="x"), r"VC cannot read the source 'c'"),
        (lambda: CS("c"), r"reads the source\(s\) \['c'\] and needs its own net="),
        (lambda: CI("c"), r"reads the source\(s\) \['c'\] and needs its own net="),
        (
            lambda: CI("x", "c", allow_interaction=False, net=_CatMLP),
            r"I cannot read the source 'c'; only a joint CI and a CS",
        ),
        (
            lambda: CI("c", net=_CatMLP) + CS("x", "c", net=_CatMLP),
            r"parent 'c' appears in more than one term",
        ),
        (lambda: CS("cc", net=_CtxLinear), r"unknown parent 'cc'"),
    ],
)
def test_a_term_refuses_a_source_it_cannot_read(terms, match):
    spec = {
        "c": SourceNode(_column),
        "x": ContinuousNode(),
        "y": ContinuousNode(terms()),
    }
    with pytest.raises(ValueError, match=match):
        CausalFlowDAG(spec)


def test_a_custom_term_that_reads_sources_gets_the_reader_rules():
    spec = {
        "c": SourceNode(_column),
        "y": ContinuousNode([_ReadsSource("c")]),
    }
    with pytest.raises(ValueError, match=r"reads the source\(s\) \['c'\] and needs"):
        validate_and_sort(spec)


def test_a_scaled_parent_reaches_the_network_next_to_a_source():
    """A joint network reads its parent scaled and its source as loaded."""
    df = _frame(40)
    spec = {
        "c": SourceNode(_column),
        "x": ContinuousNode(input_scale="minmax"),
        "y": ContinuousNode(CS("x", "c", net=_Echo)),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=1, batch_size=40, seed=0)
    flow.log_prob(df)
    x, c = flow.nodes["y"].shifts["x+c"].net.seen
    xv = df["x"].to_numpy()
    want = (xv - xv.min()) / (xv.max() - xv.min())
    np.testing.assert_allclose(x[:, 0], want, rtol=1e-6)
    np.testing.assert_array_equal(c[:, 0], df["c"].to_numpy())


def test_node_save_refuses_a_node_that_reads_a_source(tmp_path):
    flow, _ = _twins()
    with pytest.raises(ValueError, match=r"node 'y' reads the sources \['c'\]"):
        flow.nodes["y"].save(tmp_path / "y.pt")
    flow.nodes["x"].save(tmp_path / "x.pt")


def test_an_unread_source_is_refused():
    with pytest.raises(ValueError, match=r"no term reads the source 'c'"):
        CausalFlowDAG({"c": SourceNode(_column), "y": ContinuousNode()})


def test_two_shifts_with_one_key_are_refused():
    """A lone node does not run the spec checks, so the node refuses the key."""
    spec = ContinuousNode(CS("x", net=_CatMLP) + CS("x", net=_CatMLP))
    with pytest.raises(ValueError, match="two shift terms have the key 'x'"):
        Node("y", spec, {"x": "continuous"})


def test_a_source_needs_a_callable_load():
    with pytest.raises(TypeError, match=r"SourceNode\(load=\) takes a callable"):
        SourceNode("images.npy")
    with pytest.raises(TypeError, match="load"):
        SourceNode()


@pytest.mark.parametrize(
    ("term", "key", "reads"),
    [
        (lambda: CS("x", "c", net=_CatMLP), "x+c", r"\('x', 'c'\)"),
        (lambda: CS("c", net=_CtxLinear), "c", r"\('c',\)"),
    ],
)
def test_shift_curve_names_the_source_of_a_term(term, key, reads):
    spec = {
        "c": SourceNode(_column),
        "x": ContinuousNode(),
        "y": ContinuousNode(term()),
    }
    flow = CausalFlowDAG(spec)
    with pytest.raises(ValueError, match=rf"term '{re.escape(key)}' reads {reads}"):
        flow.shift_curve("y", key, np.linspace(-1, 1, 3))


def test_source_ids_must_be_numbers_exact_in_the_model_dtype():
    spec = {"c": SourceNode(_column), "y": ContinuousNode(CS("c", net=_CtxLinear))}
    flow = CausalFlowDAG(spec, seed=0)
    df = pd.DataFrame({"y": [0.0, 1.0, 2.0], "c": [3.0, 37.0, 2.0**24]})
    flow.log_prob(df)
    with pytest.raises(ValueError, match=r"'c' holds integers that torch.float32"):
        flow.log_prob(df.assign(c=[1.0, 2.0, 2.0**24 + 1]))
    for bad in ([-1.0, 1.0, 2.0], [0.0, 2.9, 2.0]):
        with pytest.raises(
            ValueError,
            match=rf"'c' must hold non-negative.*got {bad[0 if bad[0] < 0 else 1]}",
        ):
            flow.log_prob(df.assign(c=bad))
    with pytest.raises(ValueError, match=r"'c' is not numeric.*one fixed integer ID"):
        flow.log_prob(df.assign(c=["a.png", "b.png", "c.png"]))


@pytest.mark.parametrize(
    ("load", "got"),
    [
        (lambda x: x.numpy(), r"ndarray"),
        (lambda x: x[:3], r"\(3, 1\)"),
        (lambda x: x.sum(), r"\(\)"),
    ],
)
def test_a_load_must_return_a_tensor_with_one_row_per_id(load, got):
    spec = {"c": SourceNode(load), "y": ContinuousNode(CS("c", net=_CtxLinear))}
    flow = CausalFlowDAG(spec, seed=0)
    match = rf"source 'c': load must return a torch.Tensor with 300 rows, got {got}"
    with pytest.raises(ValueError, match=match):
        flow.log_prob(_frame())


def test_a_load_that_raises_or_returns_the_wrong_dtype_names_the_source():
    for load, match in [
        (
            lambda x: x[x.long().view(-1) + 1000],
            r"source 'c': load failed on its IDs: IndexError",
        ),
        (
            lambda x: x.double(),
            r"source 'c': load must return .*float32.*torch.float64",
        ),
    ]:
        spec = {"c": SourceNode(load), "y": ContinuousNode(CS("c", net=_CtxLinear))}
        with pytest.raises(ValueError, match=match):
            CausalFlowDAG(spec, seed=0).log_prob(_frame())


def test_load_gets_cpu_ids_in_the_model_dtype_and_its_output_moves_back():
    seen = []

    def load(ids):
        seen.append((ids.device.type, ids.dtype, tuple(ids.shape)))
        return ids

    spec = {"c": SourceNode(load), "y": ContinuousNode(CS("c", net=_CtxLinear))}
    flow = CausalFlowDAG(spec, seed=0).double()
    flow.log_prob(_frame(7))
    assert seen == [("cpu", torch.float64, (7, 1))]


def test_a_custom_reading_term_without_net_builds_a_flow():
    class Bare(Term):
        name = "Bare"
        module = _BareShift
        reads_sources = True

    spec = {"c": SourceNode(_column), "y": ContinuousNode([Bare("c")])}
    validate_and_sort(spec)
    assert np.isfinite(CausalFlowDAG(spec, seed=0).log_prob(_frame())).all()


def test_a_load_may_return_integer_tokens():
    spec = {
        "c": SourceNode(lambda x: x.long()),
        "y": ContinuousNode(CS("c", net=_TokenNet)),
    }
    assert np.isfinite(CausalFlowDAG(spec, seed=0).log_prob(_frame())).all()


def test_a_source_without_a_load_raises_a_type_error():
    spec = {"c": SourceNode(_column), "y": ContinuousNode(CS("c", net=CNN))}
    wire = spec_to_dict(spec)
    del wire["c"]["load"]
    for strict in (False, True):
        with pytest.raises(TypeError, match="load"):
            spec_from_dict(wire, strict=strict)


def test_to_matrix_lists_no_source_cell():
    spec = {
        "c": SourceNode(_column),
        "x": ContinuousNode(),
        "y": ContinuousNode(CS("x", "c", net=_CatMLP)),
    }
    m = CausalFlowDAG(spec, seed=0).to_matrix()
    assert list(m.index) == list(m.columns) == ["x", "y"]
    assert m.loc["x", "y"] == "CS"
    assert (m.loc[:, "x"] == "").all()


def test_a_source_spec_round_trips(tmp_path):
    """A module-level loader writes its import path, so the spec has a YAML
    form; a ``partial`` such as ``load_npy`` serializes through pickle only.
    """
    spec = {
        "s": SourceNode(_column, style="ordinal"),
        "c": SourceNode(load_npy(tmp_path / "images.npy")),
        "x": ContinuousNode(),
        "y": ContinuousNode(I("s", net=_CatMLP) + CS("x", "c", net=_CatMLP)),
    }
    wire = spec_to_dict(spec)
    assert wire["s"] == {
        "kind": "source",
        "load": "test_sources._column",
        "style": "ordinal",
    }
    assert wire["c"]["load"].args == (str(tmp_path / "images.npy"),)
    assert wire["c"]["style"] is None
    assert spec_from_dict(wire, strict=True) == spec
    assert copy.deepcopy(spec) == spec
    assert pickle.loads(pickle.dumps(spec)) == spec
    assert list(CausalFlowDAG(spec).sources) == ["s", "c"]
    plain = {k: v for k, v in spec.items() if k != "c"}
    plain["y"] = ContinuousNode(CS("x", "s", net=_CatMLP))
    wire = yaml.safe_load(yaml.dump(spec_to_dict(plain)))
    assert spec_from_dict(wire, strict=True) == plain
    wire["s"]["load"] = "NOPE"
    with pytest.raises(AttributeError, match="has no attribute 'NOPE'"):
        spec_from_dict(wire)
    wire["s"]["load"] = "tramdag.sources.__all__"
    with pytest.raises(TypeError, match=r"SourceNode\(load=\) takes a callable"):
        spec_from_dict(wire)


def test_a_partial_with_tuple_arguments_survives_a_checkpoint(tmp_path):
    spec = {
        "c": SourceNode(partial(_times, (2, 1))),
        "y": ContinuousNode(CS("c", net=_CtxLinear)),
    }
    assert SourceNode(partial(_times, (2, 1))) == spec["c"]
    assert SourceNode(partial(_times, (2, 2))) != spec["c"]
    flow = CausalFlowDAG(spec, seed=0)
    flow.save(tmp_path / "m.pt")
    assert CausalFlowDAG.load(tmp_path / "m.pt").spec == flow.spec


def test_strict_loading_refuses_a_source_that_omits_its_style():
    wire = spec_to_dict(
        {"c": SourceNode(_column), "y": ContinuousNode(CS("c", net=_CtxLinear))}
    )
    del wire["c"]["style"]
    assert spec_from_dict(wire)["c"] == SourceNode(_column)
    with pytest.raises(ValueError, match=r"node 'c': the source omits option 'style'"):
        spec_from_dict(wire, strict=True)


def test_a_lambda_loader_cannot_be_saved(tmp_path):
    spec = {
        "c": SourceNode(lambda ids: ids),
        "y": ContinuousNode(CS("c", net=_CtxLinear)),
    }
    good = CausalFlowDAG({"x": ContinuousNode()}, seed=0)
    good.save(tmp_path / "m.pt")
    with pytest.raises(ValueError, match=r"does not serialize.*source load"):
        CausalFlowDAG(spec, seed=0).save(tmp_path / "m.pt")
    assert CausalFlowDAG.load(tmp_path / "m.pt").spec == good.spec
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.pt"]


def test_a_failed_write_keeps_the_checkpoint(tmp_path, monkeypatch):
    good = CausalFlowDAG({"x": ContinuousNode()}, seed=0)
    good.save(tmp_path / "m.pt")
    before = (tmp_path / "m.pt").read_bytes()

    def refuse(self, target):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        good.save(tmp_path / "m.pt")
    assert (tmp_path / "m.pt").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.pt"]


def test_a_source_flow_fits_samples_and_round_trips_a_checkpoint(tmp_path):
    df = _frame()
    flow, _ = _twins()
    flow.fit(df, epochs=2, batch_size=100, seed=0)
    flow.save(tmp_path / "m.pt")
    loaded = CausalFlowDAG.load(tmp_path / "m.pt")
    assert loaded.spec == flow.spec
    assert np.array_equal(loaded.log_prob(df), flow.log_prob(df))
    pd.testing.assert_frame_equal(
        loaded.sample(seed=1, sources=df), flow.sample(seed=1, sources=df)
    )


def test_load_npy_gives_the_arrays_of_the_ids(tmp_path):
    images = np.arange(5 * 3 * 2, dtype=np.float64).reshape(5, 3, 2)
    np.save(tmp_path / "images.npy", images)
    load = load_npy(tmp_path / "images.npy")
    x = torch.tensor([[4.0], [0.0], [4.0]], dtype=torch.float64)
    got = load(x)
    assert got.dtype == torch.float64
    np.testing.assert_array_equal(got.numpy(), images[[4, 0, 4]])
    assert SourceNode(load) == SourceNode(load_npy(str(tmp_path / "images.npy")))
    assert load.args == (str(tmp_path / "images.npy"),)


def test_vc_reads_the_source_of_its_treatment_node():
    """A centered VC recomputes the propensity of its treatment node, which
    reads a source; queries take that column from the frame.
    """
    rng = np.random.default_rng(0)
    n = 200
    c = rng.integers(0, 3, size=n).astype(float)
    df = pd.DataFrame({"c": c, "m": rng.normal(size=n)})
    df["t"] = (rng.logistic(size=n) < df["c"]).astype(int)
    df["y"] = df["t"] * (1 + df["m"]) + rng.logistic(size=n)
    df["e"] = 0.5
    spec = {
        "c": SourceNode(_column),
        "m": ContinuousNode(),
        "t": OrdinalNode(2, CS("c", net=_CtxLinear)),
        "y": ContinuousNode(LS("m") + VC("m", t="t", propensity="e")),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=2, batch_size=100, seed=0)
    assert np.isfinite(flow.log_prob(df.drop(columns="e"))).all()


def test_sources_reach_the_net_in_the_order_written():
    """A net that reads two sources asymmetrically sees them in the order of
    the term's parents, whatever the order in the frame.
    """
    df = pd.DataFrame(
        {"x": np.arange(6.0), "c1": np.arange(6.0), "c2": np.arange(6.0)[::-1] * 7}
    )
    spec = {
        "c1": SourceNode(_column),
        "c2": SourceNode(_column),
        "x": ContinuousNode(),
        "y": ContinuousNode(CS("c2", "c1", net=_Weighted)),
    }
    flow = CausalFlowDAG(spec, seed=0)
    shift = flow.nodes["y"].shifts["c2+c1"]
    feats = _tensors(df[["c1", "c2"]], ["c1", "c2"])
    got = shift(flow._represent(feats, ["c1", "c2"]))
    np.testing.assert_array_equal(got, feats["c2"] + 10 * feats["c1"])


def test_a_scaled_parent_and_the_source_reach_the_net_in_term_order():
    """A scaled parent and the loaded source reach the network in the term's
    column order (parents, then sources).
    """
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 4.0, 9.0],
            "c": [10.0, 20.0, 30.0, 70.0],
            "y": [0.0, 1.0, 2.0, 3.0],
        }
    )
    spec = {
        "c": SourceNode(_square),
        "x": ContinuousNode(input_scale="minmax"),
        "y": ContinuousNode(CS("c", "x", net=_Echo)),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow._calibrate(df)
    node = flow.nodes["y"]
    shift = node.shifts["x+c"]
    feats = _tensors(df, ["x", "c"])
    shift(node.term_inputs(shift, feats, flow._represent(feats, ["x", "c"])))
    x, c = shift.net.seen
    xv, cv = feats["x"], feats["c"]
    np.testing.assert_allclose(x[:, 0], (xv - xv.min()) / (xv.max() - xv.min()))
    np.testing.assert_allclose(c, cv.view(-1, 1, 1).expand(-1, 2, 2))


# %% private classes -------------------------------------------------------------------
class _ReadsSource(Term):
    """A custom term that reads a source and writes no ``check``."""

    name = "ReadsSource"
    module = nn.Module
    reads_sources = True
    net = MLP


class _BareShift(ShiftModule):
    """Give a zero shift for a custom term that reads a source."""

    def __init__(self, term, schema):
        super().__init__(term)
        self.context = term.context

    def forward(self, feats):
        """Give zeros, one per row."""
        return torch.zeros(len(next(iter(feats.values()))))


class _TokenNet(nn.Module):
    """Read integer tokens and cast them to the model dtype."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_out))

    def forward(self, x, tok):
        return tok.to(x.dtype) * self.w


class _CtxLinear(nn.Module):
    """Read the one source through a bias-free linear layer."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.fc = nn.Linear(1, n_out, bias=False)

    def forward(self, x, c):
        return self.fc(c)


class _CatMLP(nn.Module):
    """Join the parents and the sources in one ``MLP``."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.mlp = MLP(n_in + 1, n_out, (4,), "relu", False)

    def forward(self, x, *context):
        return self.mlp(torch.cat([x, *context], dim=1))


class _Shapes(nn.Module):
    """Record the shapes it gets; give the first source value as the shift."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.fc = nn.Linear(1, n_out, bias=False)
        self.seen = []

    def forward(self, x, *context):
        self.seen.append((tuple(x.shape), [tuple(c.shape) for c in context]))
        return self.fc(context[0].reshape(len(x), -1)[:, :1])


class _Weighted(nn.Module):
    """Give ``c_first + 10 * c_second``: swapping the columns changes it."""

    def __init__(self, n_in, n_out):
        super().__init__()

    def forward(self, x, first, second):
        return first + 10 * second


class _Echo(nn.Module):
    """Keep the inputs it gets; give zeros."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.fc = nn.Linear(1, n_out, bias=False)
        self.seen = ()

    def forward(self, x, c):
        self.seen = (x, c)
        return self.fc(c.reshape(len(x), -1)[:, :1]) * 0
