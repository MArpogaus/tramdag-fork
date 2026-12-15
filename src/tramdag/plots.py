"""Figures of a TRAM-DAG: the DAG, the marginals, the training curve, a VC's beta.

matplotlib is an optional dependency: ``pip install "tramdag[plots]"``. It is
imported on the first call, so importing tramdag never needs it.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd

from .spec import NodeSpec, node_parents, validate_and_sort

# %% global variables ------------------------------------------------------------------
__all__ = ["plot_dag", "plot_marginals", "plot_training", "plot_varying_coefficients"]
EDGE_STYLE = {
    "LS": dict(ls="-", lw=1.3),
    "CS": dict(ls="-", lw=2.4),
    "CI": dict(ls="--", lw=1.8),
    "VC": dict(ls="-", lw=2.4),
    "VC modifier": dict(ls=":", lw=1.4),
}
EDGE_LABEL = {"VCm": "VC modifier"}
STYLES = {
    "light": dict(
        text="black",
        muted="0.4",
        node_edge="0.3",
        node_face={"continuous": "#e3f2fd", "ordinal": "#fff3e0", "source": "#eeeeee"},
        edge={"LS": "0.25", "CS": "C0", "CI": "C1", "VC": "C3", "VC modifier": "C3"},
        label_box="white",
        font_scale=1.0,
    ),
    "dark": dict(
        text="white",
        muted="0.75",
        node_edge="0.8",
        node_face={"continuous": "#1e3a5f", "ordinal": "#5c3d14", "source": "#3c4043"},
        edge={
            "LS": "0.85",
            "CS": "#4fc3f7",
            "CI": "#ffb74d",
            "VC": "#ef5350",
            "VC modifier": "#ef5350",
        },
        label_box="#202124",
        font_scale=1.0,
    ),
}
NODE_BOX = {"ordinal": "round,pad=0.0,rounding_size=0.12", "source": "square,pad=0.0"}
SOURCE_LEGEND = (
    "given: held fixed in every query;\ncauses and links to other nodes not modelled"
)
NODE_H, ROW_DY = 0.56, 1.1
INCH_PER_UNIT = 0.9
BULGE = 0.5


# %% private functions -----------------------------------------------------------------
def _import_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:
        raise ImportError(
            'tramdag.plots needs matplotlib: pip install "tramdag[plots]"'
        ) from err
    return plt


def _resolve_style(style) -> dict:
    """Give the full style: a preset name, or a dict over the light preset."""
    if style is None or isinstance(style, str):
        return STYLES[style or "light"]
    base = STYLES["light"]
    merged = base | style
    for key in ("node_face", "edge"):
        merged[key] = base[key] | style.get(key, {})
    return merged


def _pick_edge_style(name: str, st: dict) -> dict:
    """Give the line style of one edge kind in the colours of ``st``."""
    if name not in EDGE_STYLE:
        return dict(color="0.5", ls=":", lw=1.2)
    return EDGE_STYLE[name] | dict(color=st["edge"][name])


def _measure_node_width(name: str, node: NodeSpec, scale: float) -> float:
    """Wide enough for the name in bold 10 pt and the kind sub-label.

    The width follows the font scale ``scale``.
    """
    width = max(
        1.0, 0.13 * len(name) + 0.3, 0.065 * len(_format_kind_label(node)) + 0.2
    )
    return width * scale


def _format_kind_label(node: NodeSpec) -> str:
    """Give the node's kind sub-label; a source gives its class name and ``given``."""
    if node.kind == "source":
        return f"{type(node).__name__.removesuffix('SourceNode').lower()} · given"
    if node.kind == "continuous":
        return "continuous"
    return f"ordinal · {node.levels} levels"


def _pick_node_face(node, st: dict) -> str:
    """Give the face of a node's kind; a source may name its own key in ``style``."""
    faces = st["node_face"]
    if node.kind == "source":
        return faces.get(node.style, faces["source"])
    return faces[node.kind]


def _place_nodes(
    spec: dict[str, NodeSpec], scale: float
) -> tuple[dict[str, tuple[float, float]], float]:
    """Layered left-to-right positions: a node sits one layer past its parents.

    The sources come first, in the first layer.

    Within a layer the nodes follow their parents' mean row (one barycenter
    sweep), which keeps most edges short and uncrossed on the DAGs this
    package is for. Rows are centered on 0, ``ROW_DY`` apart plus the growth
    of the node height with the font scale ``scale``. Also gives the layer
    distance, which grows with the widest node.
    """
    layer_dx = max(_measure_node_width(n, spec[n], scale) for n in spec) + 1.0
    row_dy = ROW_DY + NODE_H * (scale - 1)
    sources = [n for n, node in spec.items() if node.kind == "source"]
    order = sources + validate_and_sort(spec)
    depth: dict[str, int] = {}
    layers: dict[int, list[str]] = defaultdict(list)
    for name in order:
        depth[name] = 1 + max((depth[p] for p in node_parents(spec[name])), default=-1)
        layers[depth[name]].append(name)
    pos: dict[str, tuple[float, float]] = {}
    for d in sorted(layers):
        names = layers[d]
        if d > 0:
            names.sort(
                key=lambda n: np.mean([pos[p][1] for p in node_parents(spec[n])])
            )
        for i, n in enumerate(names):
            pos[n] = (d * layer_dx, ((len(names) - 1) / 2 - i) * row_dy)
    return pos, layer_dx


def _draw_node(
    ax,
    name: str,
    node: NodeSpec,
    xy,
    st: dict,
    node_kind: bool,
    scale: float,
    text_scale: float,
):
    from matplotlib.patches import Ellipse, FancyBboxPatch

    x, y = xy
    w = _measure_node_width(name, node, scale)
    h = NODE_H * scale
    face, edge = _pick_node_face(node, st), st["node_edge"]
    if node.kind == "continuous":
        patch = Ellipse((x, y), w, h, fc=face, ec=edge, zorder=3)
    else:
        patch = FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle=NODE_BOX[node.kind],
            fc=face,
            ec=edge,
            lw=1.2,
            ls="--" if node.kind == "source" else "-",
            zorder=3,
        )
    ax.add_patch(patch)
    name_y = y + 0.06 * scale if node_kind else y
    ax.text(
        x,
        name_y,
        name,
        ha="center",
        va="center",
        fontsize=10 * text_scale,
        weight="bold",
        color=st["text"],
        zorder=4,
    )
    if node_kind:
        ax.text(
            x,
            y - 0.13 * scale,
            _format_kind_label(node),
            ha="center",
            va="center",
            fontsize=6.5 * text_scale,
            color=st["muted"],
            zorder=4,
        )
    return patch


def _compute_bulge(pos, layer_dx: float, edge, lane: float) -> float:
    """How far an edge bends out of its chord (positive = upward).

    An edge that skips layers bends away from the middle row, where the
    nodes are, by ``BULGE`` per skipped layer. An edge between two nodes of
    the middle row bends up when its first layer is even and down when it is
    odd, so the arcs of a long chain share both sides. Parallel edges of one
    pair (a VC modifier next to its CS) take separate lanes.
    """
    (x0, y0), (x1, y1) = pos[edge[0]], pos[edge[1]]
    skipped = round((x1 - x0) / layer_dx) - 1
    layer = round(x0 / layer_dx)
    side = 1 if y0 + y1 > 0 or (y0 + y1 == 0 and layer % 2 == 0) else -1
    return BULGE * skipped * side + lane


def _trace_arc(p0, p1, bulge: float, t) -> np.ndarray:
    """Give the points at ``t`` along the arc from ``p0`` to ``p1``, ``(len(t), 2)``.

    The arc is matplotlib's ``arc3``, a quadratic Bezier curve whose midpoint
    lies ``bulge`` off the chord's midpoint.
    """
    p0, p2 = np.array(p0), np.array(p1)
    d = p2 - p0
    normal = np.array([-d[1], d[0]]) / np.hypot(*d)
    control = (p0 + p2) / 2 + 2 * bulge * normal
    t = np.asarray(t, dtype=float)[:, None]
    return (1 - t) ** 2 * p0 + 2 * t * (1 - t) * control + t**2 * p2


def _detect_hit(spec, pos, pts, scale: float, skip=()) -> bool:
    """Say whether any point lies on a node other than those in ``skip``."""
    return any(
        (
            (np.abs(pts[:, 0] - x) < _measure_node_width(n, spec[n], scale) / 2 + 0.1)
            & (np.abs(pts[:, 1] - y) < NODE_H * scale / 2 + 0.1)
        ).any()
        for n, (x, y) in pos.items()
        if n not in skip
    )


def _find_clear_bulge(spec, pos, p0, p1, bulge: float, scale: float, skip) -> float:
    """Give the smallest bend near ``bulge`` whose arc misses the nodes not in ``skip``.

    Bends on both sides are tried, up to 2 units beyond ``bulge``; when none
    clears, the arc keeps ``bulge``.
    """
    t = np.linspace(0.1, 0.9, 25)
    for step in (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0):
        if not _detect_hit(spec, pos, _trace_arc(p0, p1, bulge + step, t), scale, skip):
            return bulge + step
    return bulge


def _add_arc_arrow(
    ax,
    p0,
    p1,
    bulge: float,
    style: dict,
    patch_a,
    patch_b=None,
    head=(6, 3),
    shrink_b=2,
) -> None:
    """Add an arrow along the arc from ``p0`` to ``p1``.

    An ``arc3`` connection bulges by ``rad * length / 2`` to the right of its
    direction of travel.
    """
    from matplotlib.patches import FancyArrowPatch

    dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            patchA=patch_a,
            patchB=patch_b,
            arrowstyle=f"-|>,head_length={head[0]},head_width={head[1]}",
            connectionstyle=f"arc3,rad={-2 * bulge / dist}",
            shrinkA=2,
            shrinkB=shrink_b,
            **style,
        )
    )


def _draw_edge(
    ax,
    patches,
    spec,
    pos,
    edge,
    labels: bool,
    bulge: float,
    st: dict,
    scale: float,
    text_scale: float,
) -> None:
    """Draw one edge as an arc and, with ``labels``, its term name.

    The label sits toward the child, so crossing edges into different
    children separate. It moves to the midpoint when that spot lies on a node.
    """
    parent, child, name, joint = edge
    style = _pick_edge_style(name, st)
    p0, p1 = pos[parent], pos[child]
    _add_arc_arrow(ax, p0, p1, bulge, style, patches[parent], patches[child])
    if labels:
        box = st["label_box"]
        at = _trace_arc(p0, p1, bulge, [0.62])
        if _detect_hit(spec, pos, at, scale):
            at = _trace_arc(p0, p1, bulge, [0.5])
        ax.text(
            *at[0],
            name + (" joint" if joint else ""),
            fontsize=6.5 * text_scale,
            color=style["color"],
            ha="center",
            va="center",
            zorder=2.5,
            bbox=None if box is None else dict(fc=box, ec="none", pad=0.6, alpha=0.85),
        )


def _draw_modifier(ax, patches, pos, mod: str, mid, bulge: float, st: dict) -> None:
    """Draw a VC modifier's arrow onto ``mid``, the midpoint of its treatment edge.

    ``bulge`` bends it around the nodes.
    """
    style = _pick_edge_style("VC modifier", st)
    _add_arc_arrow(
        ax, pos[mod], mid, bulge, style, patches[mod], head=(5, 2.5), shrink_b=3
    )
    ax.plot(*mid, "o", ms=3.5, color=style["color"])


def _list_dag_edges(spec, modifiers: str) -> tuple[list, list]:
    """Give the drawn edges and, in ``"edge"`` mode, ``(modifier, treatment edge)``."""
    edges, mods = [], []
    for child, node in spec.items():
        for term in node.terms:
            term_edges = [
                (parent, child, EDGE_LABEL.get(tag, tag), joint)
                for parent, tag, joint in term.cells()
            ]
            if modifiers == "edge" and term.name == "VC":
                treatment = term_edges[0]
                mods += [(e[0], treatment) for e in term_edges[1:]]
                term_edges = [treatment]
            edges += term_edges
    return edges, mods


def _compute_bulges(spec, pos, layer_dx: float, edges, scale: float) -> dict:
    """Give each edge its bend: parallel edges in lanes, every arc clear of nodes."""
    parallel = defaultdict(list)
    for edge in edges:
        parallel[edge[:2]].append(edge)
    bulges = {}
    for pair in parallel.values():
        for k, edge in enumerate(pair):
            lane = 0.35 * (k - (len(pair) - 1) / 2)
            bulge = _compute_bulge(pos, layer_dx, edge, lane)
            bulges[edge] = _find_clear_bulge(
                spec, pos, pos[edge[0]], pos[edge[1]], bulge, scale, edge[:2]
            )
    return bulges


def _compute_limits(
    spec, points, arcs, scale: float
) -> tuple[float, float, float, float]:
    """Give the axes limits: the points plus room for the arcs ``(p0, p1, bulge)``."""
    xs, ys = (np.array(v) for v in zip(*points, strict=True))
    arc_ys = [_trace_arc(*arc, np.linspace(0, 1, 11))[:, 1] for arc in arcs]
    arc_y = np.concatenate([ys, *arc_ys])
    half_w = max(_measure_node_width(n, spec[n], scale) for n in spec) / 2
    half_h = NODE_H * scale / 2
    return (
        xs.min() - half_w - 0.2,
        xs.max() + half_w + 0.2,
        min(ys.min() - half_h - 0.22, arc_y.min() - 0.2),
        max(ys.max() + half_h + 0.22, arc_y.max() + 0.2),
    )


def _draw_legend(
    ax, names: set[str], st: dict, sources: bool, text_scale: float
) -> None:
    """Add a legend of the edge kinds in ``names``, and with ``sources`` of a source."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Line2D([], [], label=e, **_pick_edge_style(e, st))
        for e in EDGE_STYLE
        if e in names
    ]
    if sources:
        face = st["node_face"]["source"]
        handles.append(Patch(fc=face, ec=st["node_edge"], ls="--", label=SOURCE_LEGEND))
    if handles:
        leg = ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=len(handles),
            fontsize=7 * text_scale,
            frameon=False,
        )
        for text in leg.get_texts():
            text.set_color(st["text"])


def _fit_legend(fig, ax) -> None:
    """Widen a new figure to its legend, so the legend does not squeeze the axes."""
    leg = ax.get_legend()
    if leg is None:
        return
    width = leg.get_window_extent().width / fig.dpi + 0.2
    fig.set_figwidth(max(fig.get_figwidth(), width))


def _draw_marginal_panel(panel, name: str, node, df, sample, colors) -> None:
    """Draw one node's observed against sampled marginal into ``panel``.

    A continuous node uses 30 bins over the central 99.8 %, so an outlier
    cannot flatten the panel. The density counts every row, also those outside
    the bins.
    """
    if node.kind == "ordinal":
        lv, w = np.arange(node.levels), 0.4
        for x, d, label, color in [
            (lv - w / 2, df, "data", colors[0]),
            (lv + w / 2, sample, "flow", colors[1]),
        ]:
            counts = d[name].value_counts(normalize=True).reindex(lv, fill_value=0)
            panel.bar(x, counts, w, label=label, color=color)
        panel.set_xticks(lv)
        panel.set_ylabel("proportion")
    else:
        edges = np.linspace(*np.quantile(df[name], [0.001, 0.999]), 31)
        width = edges[1] - edges[0]
        panel.hist(
            df[name],
            bins=edges,
            weights=np.full(len(df), 1 / (len(df) * width)),
            alpha=0.5,
            color=colors[0],
            label="data",
        )
        panel.hist(
            sample[name],
            bins=edges,
            weights=np.full(len(sample), 1 / (len(sample) * width)),
            histtype="step",
            lw=1.5,
            color=colors[1],
            label="flow",
        )
        panel.set_ylabel("density")


def _mark_stops(ax, flow) -> None:
    """Mark each node's stop epoch with a line and its best epoch with a triangle."""
    nodes = flow.nodes.items()
    bests = [nd.history["best_epoch"] for _, nd in nodes if "best_epoch" in nd.history]
    for name, nd in nodes:
        stop = len(nd.history["train"])
        ax.axvline(stop, ls="--", lw=1, color="gray")
        ax.text(
            stop,
            1.01,
            name,
            transform=ax.get_xaxis_transform(),
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=8,
            color="gray",
        )
    if bests:
        ax.scatter(
            bests,
            [1.0] * len(bests),
            marker="v",
            color="gray",
            transform=ax.get_xaxis_transform(),
            clip_on=False,
            label="best epoch",
        )


def _finish_figure(fig, path, created: bool) -> None:
    if created:
        fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")


# %% public functions ------------------------------------------------------------------
def plot_dag(
    spec_or_flow,
    *,
    labels: bool = True,
    legend: bool = True,
    node_kind: bool = True,
    modifiers: str = "edge",
    style=None,
    ax=None,
    path=None,
    title=None,
):
    """Draw the labelled DAG of a spec (or of a fitted flow).

    Layers run left to right, a node one layer past its parents. Continuous
    nodes are ellipses, ordinal nodes rounded boxes with their level count.
    A source is a dashed box in the face ``node_face["source"]``, or in the
    face that its class names in ``style``, with its ``label``. A legend
    entry says that the spec does not model its causes and its links to the
    other nodes.
    Each edge is drawn by the term that owns it: ``LS`` thin gray, ``CS`` thick
    blue, a complex intercept (``CI``) dashed orange, a ``VC`` treatment edge
    red; a multi-parent CS/CI is labelled ``joint``. A VC modifier is a dotted
    red arrow onto the treatment edge it modifies. A term without an entry in
    ``EDGE_STYLE`` draws dotted gray. ``EDGE_LABEL`` maps the ``to_matrix`` tag
    ``VCm`` to the label ``VC modifier``.

    The layout units are ``NODE_H`` for the node height and ``ROW_DY`` for the
    distance between rows. A new figure measures ``INCH_PER_UNIT`` inches per
    unit, and the fonts fit it. An edge that skips a layer bends out by
    ``BULGE`` per skipped layer; between nodes of the middle row, it bends up
    from an even layer and down from an odd one. Given axes shrink the fonts
    with the space they have per layout unit. A modifier points at the
    midpoint of its treatment edge, a position of its own.

    Parameters
    ----------
    spec_or_flow : dict[str, NodeSpec | SourceNode] | CausalFlowDAG
        The DAG to draw. A flow draws its ``spec``.
    labels : bool, optional
        Write the term name on each edge, by default True.
    legend : bool, optional
        Add a legend of the terms used, by default True.
    node_kind : bool, optional
        Write the node kind under each name, by default True.
    modifiers : str, optional
        ``"edge"`` (default) points a VC modifier at the midpoint of its
        treatment edge; ``"node"`` draws it as an edge into the outcome node.
    style : str | dict | None, optional
        ``"light"`` (default) or ``"dark"``, or a dict over the light preset
        with any of the keys of ``tramdag.plots.STYLES["light"]``: ``text``,
        ``muted``, ``node_edge``, ``node_face`` (per kind, and ``"source"``
        for the sources), ``edge`` (per
        term), ``label_box`` (``None`` for no box) and ``font_scale``.
    ax : matplotlib.axes.Axes | None, optional
        Draw into this axes; by default a new figure sized to the layout.
    path : str | Path | None, optional
        Save the figure here (150 dpi) after drawing, by default None (not
        saved).
    title : str | None, optional
        Axes title, by default none.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn into.

    Raises
    ------
    ValueError
        If the spec has no node.
    """
    plt = _import_pyplot()
    spec = getattr(spec_or_flow, "spec", spec_or_flow)
    if not spec:
        raise ValueError("plot_dag needs a spec with at least one node")
    st = _resolve_style(style)
    scale = st["font_scale"]
    pos, layer_dx = _place_nodes(spec, scale)
    edges, mods = _list_dag_edges(spec, modifiers)
    bulges = _compute_bulges(spec, pos, layer_dx, edges, scale)
    mod_arcs = []
    for mod, t_edge in mods:
        p0, p1 = pos[t_edge[0]], pos[t_edge[1]]
        mid = tuple(_trace_arc(p0, p1, bulges[t_edge], [0.5])[0])
        bulge = _find_clear_bulge(spec, pos, pos[mod], mid, 0.0, scale, (mod,))
        mod_arcs.append((mod, mid, bulge))
    x_lo, x_hi, y_lo, y_hi = _compute_limits(
        spec,
        [*pos.values(), *(mid for _, mid, _ in mod_arcs)],
        [(pos[e[0]], pos[e[1]], b) for e, b in bulges.items()]
        + [(pos[mod], mid, b) for mod, mid, b in mod_arcs],
        scale,
    )
    created = ax is None
    text_scale = scale
    if created:
        _, ax = plt.subplots(
            figsize=(
                INCH_PER_UNIT * (x_hi - x_lo),
                INCH_PER_UNIT * (y_hi - y_lo) + 0.5,
            )
        )
    else:
        box = ax.get_position()
        w, h = ax.figure.get_size_inches()
        per_unit = min(box.width * w / (x_hi - x_lo), box.height * h / (y_hi - y_lo))
        text_scale = scale * per_unit / INCH_PER_UNIT
    patches = {
        name: _draw_node(ax, name, spec[name], xy, st, node_kind, scale, text_scale)
        for name, xy in pos.items()
    }
    for edge, bulge in bulges.items():
        _draw_edge(ax, patches, spec, pos, edge, labels, bulge, st, scale, text_scale)
    for mod, mid, bulge in mod_arcs:
        _draw_modifier(ax, patches, pos, mod, mid, bulge, st)
    if legend:
        names = {e for _, _, e, _ in bulges} | ({"VC modifier"} if mods else set())
        sources = any(n.kind == "source" for n in spec.values())
        _draw_legend(ax, names, st, sources, text_scale)
        if created:
            _fit_legend(ax.figure, ax)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if title:
        ax.set_title(title, color=st["text"])
    _finish_figure(ax.figure, path, created)
    return ax


def plot_marginals(
    flow,
    df: pd.DataFrame,
    *,
    ncols: int = 3,
    seed=None,
    colors=("C0", "C1"),
    legend: str | None = "axes",
    ax=None,
    path=None,
    title="observed vs sampled marginals",
):
    """Observed vs sampled marginal of every node, one panel each.

    Ordinal nodes compare level proportions side by side; continuous nodes a
    density histogram of the data with the flow's sample as a step outline.
    The sample has as many rows as ``df`` and takes the sources of each row
    from ``df``. With sources, the plot can differ from the data without a
    bad fit (docs/model.md, "What the model cannot do").

    Parameters
    ----------
    flow : CausalFlowDAG
        The fitted flow.
    df : pd.DataFrame
        The data to compare against (the validation split, typically).
    ncols : int, optional
        Panels per row of a new figure, by default 3.
    seed : int | None, optional
        Seed of the flow's sample, by default None.
    colors : tuple[str, str], optional
        Colours of the data and of the flow's sample, by default
        ``("C0", "C1")``.
    legend : str | None, optional
        ``"axes"`` (default) puts a legend in every panel, ``"figure"`` one
        legend for the figure, ``None`` none.
    ax : sequence of matplotlib.axes.Axes | None, optional
        Draw into these panels, one per node in the flow's order; by default
        a new figure.
    path : str | Path | None, optional
        Save the figure here (150 dpi) after drawing, by default None (not
        saved).
    title : str | None, optional
        Title of a new figure, by default ``"observed vs sampled
        marginals"``; ``None`` for none. A figure passed through ``ax`` keeps
        its own title.

    Returns
    -------
    numpy.ndarray of matplotlib.axes.Axes
        The panels, in the flow's node order (unused panels of a new figure
        are switched off).
    """
    plt = _import_pyplot()
    sample = flow.sample(seed=seed, sources=df)
    created = ax is None
    if created:
        nrows = math.ceil(len(flow.order) / ncols)
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(3.6 * ncols, 2.8 * nrows), squeeze=False
        )
        for unused in axes.flat[len(flow.order) :]:
            unused.set_axis_off()
    else:
        axes = np.asarray(ax, dtype=object)
        fig = axes.flat[0].figure
    for panel, name in zip(axes.flat, flow.order, strict=False):
        _draw_marginal_panel(panel, name, flow.spec[name], df, sample, colors)
        panel.set_title(name)
        if legend == "axes":
            panel.legend(fontsize=8, frameon=False)
    if legend == "figure":
        fig.legend(
            *axes.flat[0].get_legend_handles_labels(),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=2,
            frameon=False,
        )
    if title and created:
        fig.suptitle(title)
    _finish_figure(fig, path, created)
    return axes


def plot_training(flow, *, stops=False, ax=None, path=None, title=None):
    """Draw the summed train and validation NLL per epoch.

    ``flow.history`` accumulates across ``fit`` calls, so the curves cover
    every epoch the flow has trained, not only the last call. Each validation
    entry is drawn at the epoch it was measured in, which is what keeps the two
    curves aligned when one ``fit`` validated and another did not: an
    unvalidated fit in between leaves a gap instead of shifting the curve back
    to epoch 1.

    The y axis zooms past the initial drop: its top keeps each curve after 10 %
    of its epochs, so a validation curve that rises later stays in view. The
    limits use finite values only, so a diverged epoch does not blow them up.
    The legend sits below the axes, off the curves, and the title stays left of
    the stop names. The stop marks come after the zoom, so they hang
    from the visible top.

    Parameters
    ----------
    flow : CausalFlowDAG
        The fitted flow; ``flow.history`` is read.
    stops : bool, optional
        Mark each node's stop epoch, the length of its ``history["train"]``,
        with a dashed line, and its ``history["best_epoch"]``, where a fit
        recorded one, with a triangle at the top. By default no marks. The
        triangles come from the last fit that ran ``EarlyStopping``; a fit
        without it removes ``history["best_epoch"]``.
    ax : matplotlib.axes.Axes | None, optional
        Draw into this axes; by default a new figure.
    path : str | Path | None, optional
        Save the figure here (150 dpi) after drawing, by default None (not
        saved).
    title : str | None, optional
        Axes title, by default ``"training"``.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn into.

    Raises
    ------
    TypeError
        If ``stops`` is not a bool.
    ValueError
        If ``flow.history`` is empty.
    """
    if not isinstance(stops, bool):
        raise TypeError(f"stops must be a bool, got {stops!r}")
    plt = _import_pyplot()
    hist = flow.history
    if not hist.get("train"):
        raise ValueError("plot_training needs a fitted flow; its history is empty")
    train = np.array([sum(d.values()) for d in hist["train"]])
    curves = {"train": (np.arange(1, len(train) + 1), train)}
    if hist.get("val"):
        val = np.array([sum(d.values()) for d in hist["val"]])
        curves["val"] = (np.asarray(hist["val_epoch"], dtype=float), val)
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(7.5, 3.6))
    for label, (x, curve) in curves.items():
        ax.plot(x, curve, label=f"{label} NLL (total)")
    tails = [c[len(c) // 10 :] for _, c in curves.values()]
    lo = min(c[np.isfinite(c)].min() for _, c in curves.values())
    hi = max(tail[np.isfinite(tail)].max() for tail in tails)
    if hi > lo:
        ax.set_ylim(lo - 0.05 * (hi - lo), hi)
    if stops:
        _mark_stops(ax, flow)
    ax.set_xlabel("epoch")
    ax.set_ylabel("NLL")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    ax.set_title(title or "training", loc="left")
    _finish_figure(ax.figure, path, created)
    return ax


def plot_varying_coefficients(
    flow, df: pd.DataFrame, node: str, *, by: str, t=None, ax=None, path=None
):
    r"""Draw a VC term's effect $\beta(x)$ along one modifier.

    The grid spans ``by`` over its range in ``df``, or its levels for an
    ordinal ``by``; every other node column is held at an observed median
    in ``df``, so an ordinal value stays a level. The values come from
    [`varying_coefficients`][tramdag.flow.CausalFlowDAG.varying_coefficients],
    on the node's latent scale. A dotted line marks $\beta = 0$.

    Parameters
    ----------
    flow : CausalFlowDAG
        The fitted flow.
    df : pd.DataFrame
        Rows that give the range of ``by`` and the medians of the other
        modifiers.
    node : str
        The node that carries the VC term.
    by : str
        The modifier along which to draw.
    t : str | None, optional
        The treatment of the VC term; optional when the node has one.
    ax : matplotlib.axes.Axes | None, optional
        Draw into this axes; by default a new figure.
    path : str | Path | None, optional
        Save the figure here (150 dpi) after drawing, by default None (not
        saved).

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn into.

    Raises
    ------
    ValueError
        If ``by`` is not a modifier of the node's VC term.
    """
    plt = _import_pyplot()
    vc = flow._find_vc_module(node, t)
    if by not in vc.mods:
        raise ValueError(
            f"{by!r} is not a modifier of the VC term on {vc.key!r} of node "
            f"{node!r} (has {list(vc.mods)})"
        )
    if flow.nodes[by].kind == "ordinal":
        grid = np.unique(df[by])
    else:
        grid = np.linspace(df[by].min(), df[by].max(), 200)
    nodes = [c for c in flow.order if c in df.columns]
    medians = {c: df[c].quantile(0.5, interpolation="nearest") for c in nodes}
    rows = pd.DataFrame({c: np.full(len(grid), m) for c, m in medians.items()})
    rows[by] = grid
    beta = flow.varying_coefficients(rows, node, t=t)
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(grid, beta)
    ax.axhline(0.0, ls=":", lw=1, color="gray")
    ax.set_xlabel(by)
    ax.set_ylabel(r"$\beta$" + f"({by})")
    _finish_figure(ax.figure, path, created)
    return ax
