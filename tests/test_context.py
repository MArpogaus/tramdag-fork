"""Context columns: numeric columns outside the DAG that a term network reads.

The truth is a twin flow: a context column ``c`` that a bias-free linear user
network reads is the root node ``c`` read by ``LS("c")``, once the weights
agree. Every query of the outcome node must then give the same numbers.
"""

# %% imports ---------------------------------------------------------------------------
import copy
import pickle
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch import nn

from tramdag import (
    CI,
    CS,
    LS,
    MLP,
    VC,
    CausalFlowDAG,
    ContinuousNode,
    I,
    OrdinalNode,
    plot_marginals,
)
from tramdag.spec import spec_from_dict, spec_to_dict

# %% global variables ------------------------------------------------------------------
FITS = {
    "fit": lambda f, df: f.fit(df, epochs=3, batch_size=100, seed=0),
    "fit_jointly": lambda f, df: f.fit_jointly(df, epochs=3, batch_size=100, seed=0),
    "node.fit": lambda f, df: f.nodes["y"].fit(df, epochs=3, batch_size=100, seed=0),
}


# %% private functions -----------------------------------------------------------------
def _frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    c = rng.normal(size=n)
    y = 0.5 * x + 0.8 * c + rng.logistic(size=n) / 2
    return pd.DataFrame({"x": x, "c": c, "y": y}, index=range(500, 500 + n))


def _twins():
    ctx = {
        "x": ContinuousNode(),
        "y": ContinuousNode(LS("x") + CS(context=["c"], net=_CtxLinear)),
    }
    node = {
        "x": ContinuousNode(),
        "c": ContinuousNode(),
        "y": ContinuousNode(LS("x") + LS("c")),
    }
    return CausalFlowDAG(ctx, seed=0), CausalFlowDAG(node, seed=0)


def _copy_weights(ctx, node):
    state = {
        k.replace("shifts.c.fc", "shifts.c.net.fc"): v
        for k, v in node.nodes["y"].state_dict().items()
    }
    ctx.nodes["y"].load_state_dict(state)


def _to_image(x, train):
    return x.view(-1, 1, 1).expand(-1, 2, 2) / train.std()


# %% public functions ------------------------------------------------------------------
@pytest.mark.parametrize("fit", list(FITS))
def test_a_context_column_is_a_root_node_read_by_ls(fit):
    """Every query of ``y`` agrees between the twins, after each fit path."""
    df = _frame()
    ctx, node = _twins()
    FITS[fit](ctx, df)
    FITS[fit](node, df)
    _copy_weights(ctx, node)
    assert np.array_equal(ctx.log_prob(df, nodes=["y"]), node.log_prob(df, nodes=["y"]))
    assert ctx.nll(df)["y"] == node.nll(df)["y"]
    u_ctx, u_node = ctx.abduct(df), node.abduct(df)
    pd.testing.assert_series_equal(u_ctx["y"], u_node["y"])
    grid = np.linspace(-2, 2, 5)
    assert np.array_equal(ctx.density(df, "y", grid), node.density(df, "y", grid))
    cf_ctx = ctx.sample(u=u_ctx, do={"x": 1.0}, context=df)
    cf_node = node.sample(u=u_node, do={"x": 1.0})
    np.testing.assert_allclose(cf_ctx["y"], cf_node["y"], atol=1e-4)
    pd.testing.assert_series_equal(ctx.scores(df, "y")["x"], node.scores(df, "y")["x"])
    scan = {"t": "x", "candidates": ["c"]}
    pd.testing.assert_frame_equal(
        ctx.effect_modifier_scan(df, "y", **scan),
        node.effect_modifier_scan(df, "y", **scan),
    )


def test_a_context_intercept_is_a_ci_on_a_root_node():
    """``CI(context=["c"])`` with a network that joins ``x`` and the context
    gives the theta, the likelihood and the contributions of ``CI("c")``.
    """
    df = _frame(60)
    ctx = CausalFlowDAG({"y": OrdinalNode(3, CI(context=["c"], net=_CatMLP))}, seed=0)
    node = CausalFlowDAG(
        {
            "c": ContinuousNode(),
            "y": OrdinalNode(3, CI("c", net_kwargs={"units": (4,)})),
        },
        seed=0,
    )
    state = {
        k.replace("net.", "net.mlp."): v
        for k, v in node.nodes["y"].state_dict().items()
    }
    ctx.nodes["y"].load_state_dict(state)
    df = df.assign(y=np.arange(60) % 3)
    assert np.array_equal(ctx.log_prob(df, nodes=["y"]), node.log_prob(df, nodes=["y"]))
    a = ctx.intercept_contributions(df, "y")
    b = node.intercept_contributions(df, "y")
    assert np.array_equal(a["baseline"], b["baseline"])
    assert np.array_equal(a["contributions"]["c"], b["contributions"]["c"])
    assert a["parents"] == {"c": ("c",)}


def test_a_context_only_term_gets_x_of_width_zero():
    df = _frame(20)
    flow = CausalFlowDAG({"y": ContinuousNode(CS(context=["c"], net=_Shapes))}, seed=0)
    flow.log_prob(df)
    assert flow.nodes["y"].shifts["c"].net.seen == [((20, 0), [(20, 1)])]


def test_a_context_transform_of_any_shape_reaches_the_network():
    df = _frame(20)
    term = CS(context=["c"], net=_Shapes, input_transform={"c": _to_image})
    flow = CausalFlowDAG({"y": ContinuousNode(term)}, seed=0)
    flow.fit(df, epochs=1, batch_size=20, seed=0)
    assert flow.nodes["y"].shifts["c"].net.seen[-1] == ((20, 0), [(20, 2, 2)])


def test_sample_with_context_reproduces_and_keeps_the_rows():
    """``sample(u=abduct(df), context=df)`` gives back the node columns of
    ``df``, under ``df``'s index; a new frame gives one draw per row.
    """
    df = _frame()
    flow, _ = _twins()
    flow.fit(df, epochs=2, batch_size=100, seed=0)
    back = flow.sample(u=flow.abduct(df), context=df)
    assert list(back.columns) == ["x", "y"]
    np.testing.assert_allclose(back.to_numpy(), df[["x", "y"]].to_numpy(), atol=1e-3)
    new = flow.sample(seed=0, context=df.iloc[:7])
    assert new.index.equals(df.index[:7])
    assert flow.sample(3, seed=0, context=df.iloc[:7]).shape == (7, 2)
    with pytest.raises(ValueError, match="the index of context must equal"):
        flow.sample(u=flow.abduct(df), context=df.iloc[::-1])
    with pytest.raises(ValueError, match=r"context columns \['c'\]; pass sample"):
        flow.sample(5)
    axes = plot_marginals(flow, df, seed=0)
    assert [a.get_title() for a in axes.ravel()[:2]] == ["x", "y"]
    plt.close("all")


def test_a_missing_context_column_raises_by_name():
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
        flow.sample(context=df.drop(columns="c"))
    assert flow.context == ("c",)
    assert flow.nodes["y"].context == ("c",)


@pytest.mark.parametrize(
    ("make", "error", "match"),
    [
        (lambda: CS(context="c", net=_CtxLinear), TypeError, "the string 'c'"),
        (lambda: CS(context=["c"]), ValueError, r"CS\(context=\.\.\.\) needs its own"),
        (lambda: CI(context=["c"]), ValueError, r"I\(context=\.\.\.\) needs its own"),
        (lambda: CS(), ValueError, "at least one parent or context column"),
        (lambda: CI(), ValueError, "at least one parent or context column"),
        (
            lambda: CI("a", "b", context=["c"], allow_interaction=False, net=_CatMLP),
            ValueError,
            "allow_interaction=False\\) takes no context",
        ),
        (
            lambda: CS("a", context=["c"], net=_CatMLP, input_transform="minmax"),
            ValueError,
            "a term with context takes input_transform as a mapping",
        ),
    ],
)
def test_a_term_refuses_a_wrong_context(make, error, match):
    with pytest.raises(error, match=match):
        make()


@pytest.mark.parametrize("term", [CS, CI])
def test_a_context_column_must_not_be_a_node(term):
    spec = {
        "a": ContinuousNode(),
        "y": ContinuousNode(term(context=["a"], net=_CatMLP)),
    }
    with pytest.raises(ValueError, match="context column 'a' is a node; write it as"):
        CausalFlowDAG(spec)


@pytest.mark.parametrize(
    ("term", "key", "reads"),
    [
        (lambda: CS("x", context=["c"], net=_CatMLP), "x+c", r"\('x', 'c'\)"),
        (lambda: CS(context=["c"], net=_CtxLinear), "c", r"\('c',\)"),
    ],
)
def test_shift_curve_names_the_context_of_a_term(term, key, reads):
    flow = CausalFlowDAG({"x": ContinuousNode(), "y": ContinuousNode(term())})
    with pytest.raises(ValueError, match=rf"term '{re.escape(key)}' reads {reads}"):
        flow.shift_curve("y", key, np.linspace(-1, 1, 3))


def test_two_shifts_on_one_context_column_are_refused():
    terms = CS(context=["c"], net=_CtxLinear) + CS(context=["c"], net=_CatMLP)
    with pytest.raises(ValueError, match="two shift terms have the key 'c'"):
        CausalFlowDAG({"y": ContinuousNode(terms)})


def test_context_ids_must_be_numbers_exact_in_the_model_dtype():
    flow = CausalFlowDAG(
        {"y": ContinuousNode(CS(context=["c"], net=_CtxLinear))}, seed=0
    )
    df = pd.DataFrame({"y": [0.0, 1.0, 2.0], "c": [3.0, 37.3, 2.0**24]})
    flow.log_prob(df)
    with pytest.raises(ValueError, match=r"'c' holds integers that torch.float32"):
        flow.log_prob(df.assign(c=[1.0, 2.0, 2.0**24 + 1]))
    with pytest.raises(ValueError, match=r"'c' is not numeric.*one fixed integer ID"):
        flow.log_prob(df.assign(c=["a.png", "b.png", "c.png"]))


def test_a_context_spec_round_trips():
    spec = {
        "x": ContinuousNode(),
        "y": ContinuousNode(
            I(context=["s"], net=_CatMLP)
            + CS("x", context=["c"], net=_CatMLP, input_transform={"x": "minmax"})
        ),
    }
    wire = yaml.safe_load(yaml.dump(spec_to_dict(spec)))
    assert wire["y"]["terms"][1]["options"]["context"] == ["c"]
    assert spec_from_dict(wire, strict=True) == spec
    assert copy.deepcopy(spec) == spec
    assert pickle.loads(pickle.dumps(spec)) == spec
    assert CausalFlowDAG(spec).context == ("s", "c")
    del wire["x"]["terms"][0]["options"]["context"]
    with pytest.raises(ValueError, match="omits option 'context'"):
        spec_from_dict(wire, strict=True)


def test_vc_reads_the_context_of_its_treatment_node():
    """A centered VC recomputes the propensity of its treatment node, which
    reads a context column; queries take that column from the frame.
    """
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({"c": rng.normal(size=n), "m": rng.normal(size=n)})
    df["t"] = (rng.logistic(size=n) < df["c"]).astype(int)
    df["y"] = df["t"] * (1 + df["m"]) + rng.logistic(size=n)
    df["e"] = 0.5
    spec = {
        "m": ContinuousNode(),
        "t": OrdinalNode(2, CS(context=["c"], net=_CtxLinear)),
        "y": ContinuousNode(LS("m") + VC("m", t="t", propensity="e")),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=2, batch_size=100, seed=0)
    assert np.isfinite(flow.log_prob(df.drop(columns="e"))).all()


def _tensors(df, cols):
    return {c: torch.tensor(df[c].to_numpy(), dtype=torch.float32) for c in cols}


def test_context_columns_reach_the_net_in_the_order_written():
    """A net that reads two context columns asymmetrically sees them in the
    order of ``context=``, whatever the order in the frame.
    """
    df = pd.DataFrame(
        {"x": np.arange(6.0), "c1": np.arange(6.0), "c2": np.arange(6.0)[::-1] * 7}
    )
    spec = {
        "x": ContinuousNode(),
        "y": ContinuousNode(CS(context=["c2", "c1"], net=_Weighted)),
    }
    flow = CausalFlowDAG(spec, seed=0)
    shift = flow.nodes["y"].shifts["c2+c1"]
    feats = _tensors(df[["c1", "c2"]], ["c1", "c2"])
    got = shift.shift_value(flow.nodes["y"], feats)
    np.testing.assert_array_equal(got, feats["c2"] + 10 * feats["c1"])


def test_a_mapping_transforms_a_parent_and_a_context_column_each():
    """A mapping over a parent and a context column applies each kind to its
    own column, in the term's column order (parents, then context), whatever
    the order of the mapping.
    """
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 4.0, 9.0],
            "c": [10.0, 20.0, 30.0, 70.0],
            "y": [0.0, 1.0, 2.0, 3.0],
        }
    )
    spec = {
        "x": ContinuousNode(),
        "y": ContinuousNode(
            CS(
                "x",
                context=["c"],
                net=_Echo,
                input_transform={"c": "standardize", "x": "minmax"},
            )
        ),
    }
    flow = CausalFlowDAG(spec, seed=0)
    flow._calibrate(df)
    node = flow.nodes["y"]
    shift = node.shifts["x+c"]
    feats = _tensors(df, ["x", "c"])
    shift.shift_value(node, node.features(feats) | {"c": feats["c"]})
    assert tuple(shift.input_transform.cols) == ("x", "c")
    x, c = shift.net.seen
    xv, cv = feats["x"], feats["c"]
    np.testing.assert_allclose(x[:, 0], (xv - xv.min()) / (xv.max() - xv.min()))
    np.testing.assert_allclose(c[:, 0], (cv - cv.mean()) / cv.std())


# %% private classes -------------------------------------------------------------------
class _CtxLinear(nn.Module):
    """Read the one context column through a bias-free linear layer."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.fc = nn.Linear(1, n_out, bias=False)

    def forward(self, x, c):
        return self.fc(c)


class _CatMLP(nn.Module):
    """Join the parents and the context columns in one ``MLP``."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.mlp = MLP(n_in + 1, n_out, (4,), "relu", False)

    def forward(self, x, *context):
        return self.mlp(torch.cat([x, *context], dim=1))


class _Shapes(nn.Module):
    """Record the shapes it gets; give the first context value as the shift."""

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
        return self.fc(c) * 0
