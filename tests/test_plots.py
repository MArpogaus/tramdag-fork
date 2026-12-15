"""``tramdag.plots``: every term draws, and the missing extra is named."""

# %% imports ---------------------------------------------------------------------------
import sys
from collections import defaultdict

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
import torch

mpl.use("Agg")

from tramdag import (
    CI,
    CS,
    LS,
    VC,
    CausalFlowDAG,
    ContinuousNode,
    OrdinalNode,
    SourceNode,
    plot_dag,
)
from tramdag.callbacks import EarlyStopping
from tramdag.plots import (
    STYLES,
    plot_marginals,
    plot_training,
    plot_varying_coefficients,
)


# %% private functions -----------------------------------------------------------------
def _every_term_spec():
    return {
        "x1": ContinuousNode(),
        "x2": OrdinalNode(3, CI("x1")),
        "t": OrdinalNode(2, LS("x1") + CS("x2")),
        "y": ContinuousNode(CS("x1", "x2") + VC("x1", t="t")),
    }


def _layout_names(spec):
    from tramdag.plots import _place_nodes

    return _place_nodes(spec, 1.0)[0]


# %% public functions ------------------------------------------------------------------
def test_plot_dag_draws_every_node_and_edge():
    """One patch per node, one arrow per edge, a label per edge, a legend."""
    spec = _every_term_spec()
    ax = plot_dag(spec)
    n_edges = 1 + 2 + 2 + 1 + 1
    arrows = [p for p in ax.patches if type(p).__name__ == "FancyArrowPatch"]
    assert len(ax.patches) == len(spec) + n_edges
    assert len(arrows) == n_edges
    labels = {t.get_text() for t in ax.texts}
    assert {"CI", "LS", "CS", "CS joint", "VC"} <= labels
    assert len(ax.lines) == 1
    legend = {t.get_text() for t in ax.get_legend().get_texts()}
    assert "VC modifier" in legend
    node_mode = plot_dag(spec, modifiers="node")
    assert "VC modifier" in {t.get_text() for t in node_mode.texts}
    assert not node_mode.lines
    flow = CausalFlowDAG(spec, seed=0)
    ax2 = plot_dag(flow, labels=False, legend=False, title="d")
    assert ax2.get_title() == "d"
    assert len(ax2.patches) == len(ax.patches)
    assert ax2.get_legend() is None
    assert {t.get_text() for t in ax2.texts} == {
        *spec,
        "continuous",
        "ordinal · 3 levels",
        "ordinal · 2 levels",
    }


def test_plot_dag_layers_children_past_their_parents():
    """A node sits one layer right of its deepest parent."""
    from tramdag.plots import _place_nodes

    pos, layer_dx = _place_nodes(_every_term_spec(), 1.0)
    assert [pos[n][0] / layer_dx for n in ("x1", "x2", "t", "y")] == [0, 1, 2, 3]


def test_marginals_and_training_draw_from_a_fitted_flow(ls_chain, tmp_path):
    """Both figures read the flow after a short per-node fit; ``path`` saves."""
    df = ls_chain["draw"](300, 0)[["x1", "x2"]]
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(LS("x1"))}
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(
        df,
        epochs=30,
        batch_size=100,
        validation_data=df,
        callbacks=defaultdict(lambda: [EarlyStopping(patience=8)]),
        seed=0,
    )
    axes = plot_marginals(flow, df, ncols=2, seed=0, path=tmp_path / "m.png", title="m")
    assert axes.flat[0].figure._suptitle.get_text() == "m"
    assert axes.shape == (1, 2)
    assert (tmp_path / "m.png").exists()
    ax = plot_training(flow, path=tmp_path / "t.png", title="t")
    assert ax.get_title(loc="left") == "t"
    assert len(ax.lines) == 2
    assert (tmp_path / "t.png").exists()
    stops = {n: len(nd.history["train"]) for n, nd in flow.nodes.items()}
    ax = plot_training(flow, stops=True)
    assert len(ax.lines) == 2 + len(stops)
    bests = sorted(nd.history["best_epoch"] for nd in flow.nodes.values())
    assert sorted(ax.collections[0].get_offsets()[:, 0]) == bests
    flow2 = CausalFlowDAG(spec, seed=0)
    flow2.fit(df, epochs=3, batch_size=100, seed=0)
    assert len(plot_training(flow2).lines) == 1
    with pytest.raises(TypeError, match="stops"):
        plot_training(flow, stops={"a": 1})


def test_plots_refuse_nothing_to_draw():
    """An empty spec and an unfitted flow fail by name, not inside matplotlib."""
    with pytest.raises(ValueError, match="at least one node"):
        plot_dag({})
    with pytest.raises(ValueError, match="history is empty"):
        plot_training(CausalFlowDAG({"x1": ContinuousNode()}))


def test_plots_name_the_optional_dependency(monkeypatch):
    """Without matplotlib the error says what to install."""
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match=r"tramdag\[plots\]"):
        plot_dag(_every_term_spec())


def test_the_validation_curve_keeps_its_own_epochs(ls_chain):
    """History accumulates across fits, so val must carry its epoch.

    After a fit without validation and one with it, the validation curve
    starts at the second fit's first epoch, aligned with the training curve.
    """
    df = ls_chain["draw"](200, 0)[["x1", "x2"]]
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(LS("x1"))}
    flow = CausalFlowDAG(spec, seed=0)
    flow.fit(df, epochs=3, batch_size=100, seed=0)
    flow.fit(df, epochs=2, batch_size=100, validation_split=0.2, seed=0)
    assert flow.history["val_epoch"] == [4, 5]
    ax = plot_training(flow)
    drawn = {
        line.get_label().split()[0]: [float(v) for v in line.get_xdata()]
        for line in ax.get_lines()
        if line.get_label().startswith(("train", "val"))
    }
    assert drawn["train"] == [1, 2, 3, 4, 5]
    assert drawn["val"] == [4, 5]


def test_plots_draw_into_given_axes_and_take_a_style(ls_chain):
    """ax= draws into the caller's layout; style and node_kind change the look."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2)
    ax = plot_dag(_every_term_spec(), ax=left, style="dark", node_kind=False)
    assert ax is left
    assert len(fig.axes) == 2
    texts = {t.get_text() for t in left.texts}
    assert "continuous" not in texts
    assert {t.get_color() for t in left.texts if t.get_text() == "x1"} == {"white"}
    df = ls_chain["draw"](200, 1)[["x1", "x2"]]
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(LS("x1"))}
    flow = CausalFlowDAG(spec, seed=0).fit(df, epochs=2, validation_split=0.2, seed=0)
    assert plot_training(flow, ax=right) is right
    fig2, panels = plt.subplots(1, 2)
    out = plot_marginals(flow, df, ax=panels, legend="figure", title=None)
    assert list(out) == list(panels)
    assert fig2._suptitle is None
    assert len(fig2.legends) == 1
    assert all(p.get_legend() is None for p in panels)


def test_plot_varying_coef_draws_the_vc_effect(ls_chain):
    """One line of beta along the modifier, as varying_coefficients gives it."""
    import numpy as np

    rng = np.random.default_rng(0)
    n = 300
    x = rng.normal(size=n)
    t = (rng.random(n) < 0.5).astype(float)
    df = pd.DataFrame({"x": x, "t": t, "y": x + (1 + x) * t + rng.logistic(size=n)})
    spec = {
        "x": ContinuousNode(),
        "t": OrdinalNode(2),
        "y": ContinuousNode(LS("x") + VC("x", t="t")),
    }
    flow = CausalFlowDAG(spec, seed=0).fit(df, epochs=2, seed=0)
    ax = plot_varying_coefficients(flow, df, "y", by="x")
    line = ax.get_lines()[0]
    grid = pd.DataFrame({"x": line.get_xdata()})
    assert np.allclose(line.get_ydata(), flow.varying_coefficients(grid, "y"))


@pytest.mark.parametrize("by", ["t", "zz"])
def test_plot_varying_coef_refuses_a_non_modifier(by):
    rng = np.random.default_rng(0)
    x = rng.normal(size=100)
    t = (rng.random(100) < 0.5).astype(float)
    df = pd.DataFrame({"x": x, "t": t, "y": x + t + rng.logistic(size=100)})
    spec = {
        "x": ContinuousNode(),
        "t": OrdinalNode(2),
        "y": ContinuousNode(LS("x") + VC("x", t="t")),
    }
    flow = CausalFlowDAG(spec, seed=0).fit(df, epochs=1, seed=0)
    with pytest.raises(ValueError, match="not a modifier"):
        plot_varying_coefficients(flow, df, "y", by=by)


def test_plot_training_survives_a_diverged_epoch(ls_chain):
    """An infinite NLL in the history must not blow the zoom up."""
    import math

    df = ls_chain["draw"](200, 2)[["x1", "x2"]]
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode(LS("x1"))}
    flow = CausalFlowDAG(spec, seed=0).fit(df, epochs=20, validation_split=0.2, seed=0)
    flow.nodes["x2"].history["val"][12] = math.inf
    lo, hi = plot_training(flow).get_ylim()
    assert math.isfinite(lo)
    assert math.isfinite(hi)


def _long_name_spec():
    return {
        "age_at_baseline": ContinuousNode(),
        "severity_grade_at_week_twelve": OrdinalNode(6, LS("age_at_baseline")),
        "outcome": ContinuousNode(
            CS("age_at_baseline", "severity_grade_at_week_twelve")
        ),
    }


@pytest.mark.parametrize("given_ax", [False, True])
@pytest.mark.parametrize("font_scale", [1.0, 2.5])
def test_plot_dag_node_text_fits_its_box_at_any_font_scale(font_scale, given_ax):
    """Name and kind label of every node lie inside the node's patch."""
    import matplotlib.pyplot as plt

    spec = _long_name_spec()
    style = {"font_scale": font_scale}
    if given_ax:
        fig, ax = plt.subplots(figsize=(6.5, 2.6))
        plot_dag(spec, ax=ax, style=style)
    else:
        ax = plot_dag(spec, style=style)
        fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    node_patches = ax.patches[: len(spec)]
    kinds = {"continuous", "ordinal · 6 levels"}
    node_texts = [t for t in ax.texts if t.get_text() in set(spec) | kinds]
    assert len(node_texts) == 2 * len(spec)
    for i, name in enumerate(spec):
        box = node_patches[i].get_window_extent(renderer)
        for text in node_texts[2 * i : 2 * i + 2]:
            ext = text.get_window_extent(renderer)
            assert box.x0 <= ext.x0 + 1e-6, (name, text)
            assert ext.x1 <= box.x1 + 1e-6, (name, text)
            assert box.y0 <= ext.y0 + 1e-6, (name, text)
            assert ext.y1 <= box.y1 + 1e-6, (name, text)
    axes_box = ax.get_window_extent(renderer)
    for patch in node_patches:
        box = patch.get_window_extent(renderer)
        assert axes_box.x0 <= box.x0 + 1e-6
        assert box.x1 <= axes_box.x1 + 1e-6
        assert axes_box.y0 <= box.y0 + 1e-6
        assert box.y1 <= axes_box.y1 + 1e-6
    legend_box = ax.get_legend().get_window_extent(renderer)
    assert not any(
        legend_box.overlaps(p.get_window_extent(renderer)) for p in node_patches
    )
    edge_labels = [t for t in ax.texts if t not in node_texts]
    assert edge_labels
    assert not any(
        legend_box.overlaps(t.get_window_extent(renderer)) for t in edge_labels
    )
    plt.close(fig)


def _complete_dag_spec(n=5):
    from tramdag import spec_from_dict

    names = [chr(ord("a") + i) for i in range(n)]
    return spec_from_dict(
        {
            name: {
                "kind": "continuous",
                "terms": [{"term": "I", "parents": [], "options": {}}]
                + [{"term": "LS", "parents": [p], "options": {}} for p in names[:i]],
            }
            for i, name in enumerate(names)
        },
        strict=False,
    )


def test_plot_dag_complete_dag_keeps_edge_labels_and_arcs_apart():
    """Five nodes, all edges: labels apart, off other arcs, arcs off nodes."""
    from tramdag.plots import (
        _compute_bulges,
        _detect_hit,
        _list_dag_edges,
        _place_nodes,
        _trace_arc,
    )

    spec = _complete_dag_spec()
    ax = plot_dag(spec)
    labels = np.array(
        [t.get_position() for t in ax.texts if t.get_text() == "LS"], dtype=float
    )
    assert len(labels) == 10
    apart = np.hypot(*(labels[:, None, :] - labels[None, :, :]).transpose(2, 0, 1))
    assert apart[np.triu_indices(len(labels), 1)].min() > 0.25
    pos, layer_dx = _place_nodes(spec, 1.0)
    edges, _ = _list_dag_edges(spec, "edge")
    bulges = _compute_bulges(spec, pos, layer_dx, edges, 1.0)
    along = np.linspace(0, 1, 200)
    for edge, bulge in bulges.items():
        ends = pos[edge[0]], pos[edge[1]]
        arc = _trace_arc(*ends, bulge, np.linspace(0.1, 0.9, 25))
        assert not _detect_hit(spec, pos, arc, 1.0, edge[:2]), edge
        at = _trace_arc(*ends, bulge, [0.62])[0]
        for other, other_bulge in bulges.items():
            if other is not edge:
                other_ends = pos[other[0]], pos[other[1]]
                gap = np.hypot(
                    *(_trace_arc(*other_ends, other_bulge, along) - at).T
                ).min()
                assert gap > 0.2, (edge[:2], other[:2])


@pytest.mark.parametrize("style", ["light", "dark"])
def test_plot_dag_draws_a_source_of_any_type_by_its_family(style):
    """A source type that the plot does not know draws dashed, in the source
    face, with its label and a legend entry; its edges keep the term styles.
    """
    import matplotlib.pyplot as plt

    spec = {
        "scan": ScanSourceNode(),
        "x": ContinuousNode(),
        "z": ContinuousNode(),
        "y": ContinuousNode(CS("x", "scan", net=_Net) + LS("z")),
    }
    ax = plot_dag(spec, style=style)
    texts = {t.get_text() for t in ax.texts}
    assert {"scan", "scan · given", "CS joint", "LS"} <= texts
    source = ax.patches[list(_layout_names(spec)).index("scan")]
    assert source.get_linestyle() == "--"
    face = mpl.colors.to_rgba(STYLES[style]["node_face"]["source"])
    assert source.get_facecolor() == face
    others = [p for p in ax.patches[: len(spec)] if p is not source]
    assert all(p.get_linestyle() != "--" for p in others)
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend[-1] == (
        "given: held fixed in every query;\n"
        "causes and links to other nodes not modelled"
    )
    plt.close("all")


def test_a_wide_source_legend_does_not_squeeze_a_small_dag():
    """A new figure grows to its legend, so the legend lies inside it."""
    import matplotlib.pyplot as plt

    spec = {
        "scan": ScanSourceNode(),
        "x": ContinuousNode(),
        "y": ContinuousNode(CI("x") + CS("scan", net=_Net)),
    }
    ax = plot_dag(spec)
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend = ax.get_legend().get_window_extent(renderer)
    assert legend.x0 >= 0
    assert legend.x1 <= fig.bbox.width
    plt.close("all")


@pytest.mark.parametrize(
    ("key", "face"), [("ordinal", "ordinal"), ("nope", "source"), (None, "source")]
)
def test_a_source_class_names_its_face(key, face):
    import matplotlib.pyplot as plt

    cls = type("KeySourceNode", (ScanSourceNode,), {"style": key})
    spec = {"k": cls(), "y": ContinuousNode(CS("k", net=_Net))}
    ax = plot_dag(spec)
    patch = ax.patches[list(_layout_names(spec)).index("k")]
    assert patch.get_facecolor() == mpl.colors.to_rgba(
        STYLES["light"]["node_face"][face]
    )
    assert "key · given" in {t.get_text() for t in ax.texts}
    plt.close("all")


@pytest.mark.parametrize("backend", ["svg", "pdf"])
def test_plot_dag_draws_on_a_vector_backend(backend):
    """A new figure measures its legend on a backend without an Agg canvas."""
    import matplotlib.pyplot as plt

    plt.switch_backend(backend)
    try:
        ax = plot_dag({"x": ContinuousNode(), "y": ContinuousNode(LS("x"))})
        assert ax.get_legend() is not None
    finally:
        plt.close("all")
        plt.switch_backend("Agg")


# %% public classes --------------------------------------------------------------------
class ScanSourceNode(SourceNode):
    """A source type that no plot code names."""

    def load(self, x):
        """Give ``x``."""
        return x


# %% private classes -------------------------------------------------------------------
class _Net(torch.nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.fc = torch.nn.Linear(n_in + 1, n_out, bias=False)

    def forward(self, x, scan):
        return self.fc(torch.cat([x, scan], dim=1))
