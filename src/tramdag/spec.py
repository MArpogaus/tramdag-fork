"""The DAG specification: nodes, terms, validation and (de)serialization.

A model is one dict of [`ContinuousNode`][], [`OrdinalNode`][] and the
sources ([`SourceNode`][tramdag.sources.SourceNode]). Each node declares its
transformation as an additive formula of [`Term`][] subclasses, a ``+`` sum,
whose first entry is the intercept ([`Intercept`][], written or prepended as
``I()``) followed by shifts ([`LinearShift`][], [`ComplexShift`][],
[`VaryingCoefficient`][]).
The paper's symbols ``I``, ``LS``, ``CS``, ``VC`` are the same classes;
``SI()`` and ``CI(*parents)`` are the two intercept spellings with their
arity checked.

[`validate_and_sort`][] checks that every parent exists and enters through
exactly one edge-owning term (VC modifiers may repeat) and gives the
topological order. [`spec_to_dict`][] and [`spec_from_dict`][] are the
checkpoint form. What the terms mean is ``docs/model.md``.

The ``NodeSpec`` union follows the classes, because Python evaluates the union
at definition time. The alias block at the end holds the paper's symbols,
the notation of the docs and the spelling nearly every caller uses.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import importlib
import sys
from graphlib import CycleError, TopologicalSorter

from torch import nn

from .modules import (
    ComplexShiftModule,
    LinearShiftModule,
    VaryingCoefficientModule,
    intercept_module,
)
from .networks import MLP
from .sources import SourceNode

# %% global variables ------------------------------------------------------------------
DEFAULT_TRANSFORM = "bernstein"
INPUT_TRANSFORMS = ("minmax", "standardize")


# %% private functions -----------------------------------------------------------------
def _wire_class(name: str, base: type, noun: str) -> type:
    """Give the class that a serialized ``term:`` or ``source:`` entry names.

    A bare name is an attribute of the module that defines ``base``. A dotted
    path ``my.pkg.module.ClassName`` is imported, which is how a custom term or
    source travels through a checkpoint. ``noun`` names the entry in errors.

    Raises
    ------
    ValueError
        If the name resolves to nothing, or to something that is not a
        ``base`` subclass.
    """
    try:
        if "." in name:
            module_name, _, attr = name.rpartition(".")
            cls = getattr(importlib.import_module(module_name), attr)
        else:
            cls = getattr(sys.modules[base.__module__], name)
    except (ImportError, AttributeError) as err:
        raise ValueError(
            f"unknown {noun} {name!r}. A custom {noun} serializes as its import "
            "path, module.ClassName, and that module must be importable here."
        ) from err
    if not (isinstance(cls, type) and issubclass(cls, base)):
        raise ValueError(  # noqa: TRY004
            f"unknown {noun} {name!r}: it is not a tramdag.{base.__name__} subclass"
        )
    return cls


def _net_class(net) -> type[nn.Module]:
    """Give the network class that ``net=`` names: a class or its import path.

    A string resolves as ``module.ClassName`` with ``importlib``, so the error
    of a failing import names its real cause.

    Raises
    ------
    TypeError
        If ``net`` is no ``nn.Module`` class, such as an instance or a
        function.
    ValueError
        If the path does not import, or is a bare name without a module.
    """
    if isinstance(net, str):
        module_name, _, attr = net.rpartition(".")
        try:
            cls = getattr(importlib.import_module(module_name), attr)
        except (ImportError, AttributeError, ValueError) as err:
            hint = (
                "a class defined in a script or notebook loads only where it "
                "is defined; define it in an importable module"
                if module_name == "__main__"
                else "write the full import path of a class, for example "
                "'tramdag.networks.MLP'"
            )
            raise ValueError(f"net {net!r} does not import: {err!r}; {hint}") from err
        if not (isinstance(cls, type) and issubclass(cls, nn.Module)):
            raise TypeError(f"net {net!r} is not an nn.Module class")
        return cls
    if not (isinstance(net, type) and issubclass(net, nn.Module)):
        raise TypeError(
            "net takes an nn.Module class that tramdag builds as "
            f"net(n_in, n_out, **net_kwargs), got {net!r}"
        )
    return net


def _check_source_reader(name: str, term: Term, spec: dict) -> None:
    """Refuse a ``CI`` or ``CS`` that cannot read its source parents.

    Raises
    ------
    ValueError
        If the default ``MLP``, which reads node parents only, meets a
        source. If ``input_transform`` names a source. If a term of sources
        only carries the plain ``input_transform``.
    """
    read = [p for p in term.parents if spec[p].kind == "source"]
    if read and getattr(term, "net", None) is MLP:
        raise ValueError(
            f"node {name!r}: {term.name}(...) reads the source(s) {read!r} and "
            "needs its own net=; the default MLP reads the node parents only"
        )
    value = getattr(term, "input_transform", None)
    if isinstance(value, dict) and (named := [p for p in read if p in value]):
        raise ValueError(
            f"node {name!r}: input_transform names the source {named[0]!r}; the "
            "load() of the source is its transform"
        )
    if read and len(read) == len(term.parents) and value:
        raise ValueError(
            f"node {name!r}: {term.name}({', '.join(read)}) reads sources only "
            "and takes no input_transform; the load() of a source is its "
            "transform"
        )


def _nested(value, seq: type):
    """Give ``value`` with every list and tuple as ``seq``, at any depth."""
    if isinstance(value, (list, tuple)):
        return seq(_nested(v, seq) for v in value)
    if isinstance(value, dict):
        return {k: _nested(v, seq) for k, v in value.items()}
    return value


def _network(net, net_kwargs: dict | None, preset: dict) -> tuple[type, dict]:
    """Give a term's network class and its keyword arguments.

    For ``MLP`` the keyword arguments merge over the term's ``preset``; any
    other class keeps them as written. Lists become tuples at any depth.
    """
    cls = _net_class(net)
    kwargs = _nested(dict(net_kwargs or {}), tuple)
    return cls, (preset | kwargs if cls is MLP else kwargs)


def _wire_name(cls: type, name: str, home: str) -> str:
    """Give ``name`` when the module ``home`` holds ``cls`` under it, else its path."""
    if getattr(sys.modules[home], name, None) is cls:
        return name
    return f"{cls.__module__}.{cls.__name__}"


def _serialized_source(node: SourceNode) -> dict:
    """Give one source's wire entry: its class name or import path, its options."""
    cls = type(node)
    name = _wire_name(cls, cls.__name__, SourceNode.__module__)
    return {"kind": node.kind, "source": name, "options": _nested(vars(node), list)}


def _serialized(term: Term) -> dict:
    """Give one term's wire entry: its name, its parents, its other options.

    ``parents`` is the one entry the wire keeps out of ``options``: it is a
    positional argument of every term constructor, and a hand-written spec
    names it that way. A term of this module is written by its name; any
    other class by its import path, ``module.ClassName``.
    """
    options = term.options()
    parents = options.pop("parents")
    net = options.get("net")
    if isinstance(net, type):
        options["net"] = f"{net.__module__}.{net.__name__}"
    return {
        "term": _wire_name(type(term), term.name, __name__),
        "parents": list(parents),
        "options": _nested(options, list),
    }


def _check_written(
    name: str, ordinal: bool, schema: dict, wire: dict, term: Term
) -> None:
    """Raise if the wire entry of ``term`` omits one of its acting options."""
    for k in term.acting_options(ordinal, schema):
        if k not in wire["options"]:
            raise ValueError(f"node {name!r}: term {wire['term']!r} omits option {k!r}")


def _checked_input_transform(term: Term, value):
    """Give ``input_transform`` back, or refuse a value the term cannot apply.

    The plain form is one transform for every continuous network input; the
    mapping form names a transform per input, as ``{input: transform}``. A
    mapping key must be an input that the term reads through its network.

    Raises
    ------
    ValueError
        If a transform is neither a known name nor a callable
        ``fn(x, train)``, or a mapping key names no network input.
    """
    expected = (
        "input_transform must be 'minmax', 'standardize', a callable "
        "fn(x, train) or a mapping of these, got"
    )
    if not isinstance(value, dict):
        if value is not None and not (callable(value) or value in INPUT_TRANSFORMS):
            raise ValueError(f"{expected} {value!r}")
        return value
    inputs = term.network_parents
    for key, entry in value.items():
        if not (callable(entry) or entry in INPUT_TRANSFORMS):
            raise ValueError(f"{expected} {entry!r} for {key!r}")
        if key not in inputs:
            raise ValueError(
                f"{term.name}(...): input_transform names {key!r}, which the "
                f"term does not read through its network; it reads {inputs!r}"
            )
    return dict(value)


def _check_term(value) -> Term:
    """Take one entry of a formula to a [`Term`][].

    Raises
    ------
    TypeError
        If the entry is not a term.
    """
    if isinstance(value, Term):
        return value
    raise TypeError(
        "a transformation is built from terms (I/LS/CS/VC), got "
        f"{type(value).__name__}. A '+' sum is already a flat list, so do "
        "not nest one inside another list: write a sum."
    )


def _normalize_terms(value):
    """Flatten a node's formula into its canonical term list.

    Accepted: ``None`` (a root node), one term, a ``+`` sum, or a list of
    terms. A ``+`` sum is already flat, so
    a list of lists is a mistake rather than a shape to flatten.

    The canonical form starts with the intercept: a formula written
    without one gets ``I()`` prepended, so ``terms[0]`` is always the
    intercept term. Exactly one intercept is allowed, and it must come
    first when written; a root node (``None``) gives ``[I()]``.
    """
    if value is None:
        return [Intercept()]
    written = value if isinstance(value, (list, tuple)) else [value]
    items = [_check_term(e) for e in written]
    intercept_at = [i for i, t in enumerate(items) if isinstance(t, Intercept)]
    if len(intercept_at) > 1:
        parented = [t for t in items if isinstance(t, Intercept) and t.parents]
        if len(parented) > 1:
            raise ValueError(
                "a formula takes exactly one intercept term. For an additive "
                "intercept write CI("
                + ", ".join(repr(p) for t in parented for p in t.parents)
                + ", allow_interaction=False), not several intercept terms."
            )
        raise ValueError(
            "a formula takes exactly one intercept term, and CI(...) already "
            "contains the baseline; drop the extra I/SI"
        )
    if not intercept_at:
        return [Intercept(), *items]
    if intercept_at[0] != 0:
        raise ValueError(
            "the intercept term comes first: write "
            "I(...) + <shifts>, not the other way around"
        )
    return items


def _check_term_parents(name: str, term: Term, spec: dict[str, NodeSpec]) -> None:
    """Refuse an unknown parent or a source the term cannot read.

    A term that reads sources then runs the reader rules.
    """
    for p in term.parents:
        if p not in spec:
            raise ValueError(f"node {name!r}: unknown parent {p!r}")
        if spec[p].kind == "source" and not term.reads_sources:
            raise ValueError(
                f"node {name!r}: {term.name} cannot read the source {p!r}; "
                "only a joint CI and a CS read sources"
            )
    if term.reads_sources:
        _check_source_reader(name, term, spec)


def _check_node(name: str, node: NodeSpec, spec: dict[str, NodeSpec]) -> None:
    """Validate one node against the spec: parents exist, each owns one edge.

    A term validates its own shape when it is built (arity, option
    values); what needs the spec runs here: the parents exist, a term that
    reads sources follows the reader rules, and ``VC`` follows its
    treatment and centering rules through the term's ``check``.

    Raises
    ------
    ValueError
        If a parent is unknown, a term that cannot read sources names one, a
        term's spec-level rules fail, or a parent enters through more than
        one edge-owning term.
    """
    seen: set[str] = set()
    for term in node.terms:
        _check_term_parents(name, term, spec)
        term.check(name, spec)
        for p in term.edge_parents:
            if p in seen:
                raise ValueError(
                    f"node {name!r}: parent {p!r} appears in more than one "
                    "term. Each parent must enter through exactly one "
                    "edge-owning term. Only VC modifiers may repeat."
                )
            seen.add(p)


def _topological_order(spec: dict[str, NodeSpec]) -> list[str]:
    """Topologically sort the modelled nodes with ``graphlib.TopologicalSorter``.

    Dependencies are ``pa(x_i)``, the union of all term parents, without the
    sources. Ready nodes are emitted in sorted batches, so the order is
    deterministic.

    Raises
    ------
    ValueError
        If the graph has a cycle.
    """
    sorter = TopologicalSorter(
        {
            name: [p for p in node_parents(node) if spec[p].kind != "source"]
            for name, node in spec.items()
            if node.kind != "source"
        }
    )
    try:
        sorter.prepare()
    except CycleError as err:
        raise ValueError(
            f"graph has a cycle among {sorted(set(err.args[1]))}"
        ) from None
    order: list[str] = []
    while sorter.is_active():
        ready = sorted(sorter.get_ready())
        order.extend(ready)
        sorter.done(*ready)
    return order


# %% public functions ------------------------------------------------------------------
def SI(**options) -> Intercept:
    """Build the simple-intercept baseline, the paper's SI: ``I()`` without parents.

    Parameters
    ----------
    **options
        As for [`Intercept`][]; transform keywords go in ``transform_kwargs``.

    Returns
    -------
    Intercept
        The parentless intercept term.
    """
    return Intercept(**options)


def CI(*parents: str, **options) -> Intercept:
    """Build the complex intercept, the paper's CI: ``I`` with parents.

    Parameters
    ----------
    *parents : str
        Parent names, at least one. A parent can be a source.
    **options
        As for [`Intercept`][].

    Returns
    -------
    Intercept
        The parent-conditioned intercept term.

    Raises
    ------
    ValueError
        If no parent is given.
    """
    if not parents:
        raise ValueError(
            "CI() needs at least one parent; the parentless baseline is SI()"
        )
    return Intercept(*parents, **options)


def node_parents(node: NodeSpec) -> list[str]:
    """Give the parent names that the terms of a node reference.

    Parameters
    ----------
    node : NodeSpec
        The node specification.

    Returns
    -------
    list[str]
        The parent names, ordered by first appearance, without
        duplicates.
    """
    seen: dict[str, None] = {}
    for term in node.terms:
        for p in term.parents:
            seen.setdefault(p, None)
    return list(seen)


def validate_and_sort(spec: dict[str, NodeSpec]) -> list[str]:
    """Validate the spec and return a topological ordering of the nodes.

    Edge ownership: every parent must enter through exactly one
    edge-owning term. Edge-owning are all parents of I/LS/CS terms and
    the ``t`` of a VC term. VC *modifiers* are exempt and can repeat
    across terms. A source is a parent of a ``CI`` or a ``CS`` only, and
    at least one term reads it.

    Parameters
    ----------
    spec : dict[str, NodeSpec | SourceNode]
        The DAG specification.

    Returns
    -------
    list[str]
        The modelled node names in topological order, without the sources.

    Raises
    ------
    ValueError
        If a parent is unknown, a parent enters through more than one
        edge-owning term, a VC treatment is unsupported, a source breaks a
        rule of the sources, or the graph has a cycle.
    """
    sources = [name for name, node in spec.items() if node.kind == "source"]
    for name in sources:
        if spec[name].terms:
            raise ValueError(f"the source {name!r} takes no terms and no parents")
    for name, node in spec.items():
        if node.kind != "source":
            _check_node(name, node, spec)
    read = {p for node in spec.values() for p in node_parents(node)}
    for name in sources:
        if name not in read:
            raise ValueError(f"no term reads the source {name!r}; drop it or read it")
    return _topological_order(spec)


def spec_to_dict(spec: dict[str, NodeSpec]) -> dict:
    """Give the serialized representation of a spec, for checkpoints.

    A term serializes as its term name, its parents and **every** option it
    carries, so the result describes the model in full and does not depend on
    what the defaults happen to be today. A hand-written spec may still name
    only the options it cares about: [`spec_from_dict`][] passes them to the
    term's constructor, which fills in the rest.

    The result is JSON- and YAML-safe (tuples become lists at any depth), so a
    spec round-trips through ``json``/YAML as well as through
    ``torch.save``, except when a term carries a *callable*
    ``input_transform``, which serializes only through pickle
    (``torch.save``); the network guide (docs/networks.md) holds the rule.

    A custom term is written as its import path, ``module.ClassName``, and
    [`spec_from_dict`][] imports it from there. A term's ``net`` is written
    the same way, without a check, so the class must import from that path.
    Such a class must be defined at module level; one defined in ``__main__``
    (a script, a notebook cell) loads in the same process only.

    ``net_kwargs`` is written as the term holds it: for ``MLP`` the preset
    merged with the given options, for any other class only the options
    given. The own defaults of such a class are not written, so a change of
    them changes a loaded model.

    Parameters
    ----------
    spec : dict[str, NodeSpec]
        The DAG specification.

    Returns
    -------
    dict
        The serialized spec. ``spec_from_dict`` inverts it.
    """
    out = {}
    for name, node in spec.items():
        if node.kind == "source":
            out[name] = _serialized_source(node)
            continue
        d = {
            "kind": node.kind,
            "terms": [_serialized(t) for t in node.terms],
        }
        if node.kind == "ordinal":
            d["levels"] = node.levels
        out[name] = d
    return out


def _source_from_wire(name: str, entry: dict, strict: bool) -> SourceNode:
    """Rebuild one source; ``strict`` refuses an omitted ``__init__`` option."""
    cls = _wire_class(who := entry["source"], SourceNode, "source")
    options = _nested(entry["options"], tuple)
    try:
        source = cls(**options)
    except TypeError as err:
        raise ValueError(f"node {name!r}: source {who!r}: {err}") from err
    if strict and (gap := vars(source).keys() - options.keys()):
        raise ValueError(f"node {name!r}: source {who!r} omits option {min(gap)!r}")
    return source


def spec_from_dict(d: dict, *, strict: bool = False) -> dict[str, NodeSpec]:
    """Rebuild a spec from its serialized form.

    Each term is rebuilt through its class, so a wrong arity fails as the
    term's own ``ValueError`` and a misspelled key as Python's own
    ``TypeError``; for a source, as a ``ValueError`` naming the node. An option
    the entry does not mention takes its default, unless ``strict`` is set.

    Parameters
    ----------
    d : dict
        The serialized spec, as produced by [`spec_to_dict`][].
    strict : bool, optional
        Refuse an entry that omits an option that shapes its term, see
        [`acting_options`][tramdag.spec.Term.acting_options], or an option of
        a source's ``__init__``. Default False.

    Returns
    -------
    dict[str, NodeSpec]
        The node specification, keyed by node name.

    Raises
    ------
    ValueError
        If the entry names an unknown term or source, a term's checks or a
        source's ``__init__`` refuse it, or ``strict`` finds an omitted option.
    TypeError
        If a term does not take an option the entry names.
    """
    schema = {
        n: "continuous" if e["kind"] == "continuous" else e.get("levels")
        for n, e in d.items()
    }
    spec: dict[str, NodeSpec] = {}
    for name, entry in d.items():
        if entry["kind"] == "source":
            spec[name] = _source_from_wire(name, entry, strict)
            continue
        terms = []
        for t in entry["terms"]:
            cls = _wire_class(t["term"], Term, "term")
            term = cls.from_serialized(tuple(t["parents"]), t["options"])
            if strict:
                _check_written(name, entry["kind"] == "ordinal", schema, t, term)
            terms.append(term)
        if entry["kind"] == "continuous":
            spec[name] = ContinuousNode(terms)
        elif entry["kind"] == "ordinal":
            spec[name] = OrdinalNode(int(entry["levels"]), terms)
        else:
            raise ValueError(f"node {name!r}: unknown kind {entry['kind']!r}")
    return spec


# %% public classes --------------------------------------------------------------------
class Term:
    """One additive term of a node's transformation; each kind is a subclass.

    Terms add: ``I("a") + CS("b")`` is the plain list of the two terms, a
    node's formula. A term is plain data (comparable, hashable,
    serializable by [`spec_to_dict`][]) and knows its own spec-level rules
    (``check``, ``edge_parents``, ``cells``, ``classical``). ``module`` is the
    class in [`modules`][tramdag.modules] that trains it, constructed as
    ``module(term, schema)``; the intercept slot adds ``n_params``.

    A new network needs no subclass: ``CI``, ``CS`` and ``VC`` take any
    ``nn.Module`` class as ``net=``. Subclass to add a term behavior, on one
    of two paths. A shift subclasses ``Term`` with a
    [`ShiftModule`][tramdag.modules.ShiftModule] subclass as ``module``; an
    intercept subclasses [`Intercept`][] with an
    [`InterceptModule`][tramdag.modules.InterceptModule] subclass as
    ``module``. Either way, set ``name`` (what the ``term`` key serializes)
    and ``module`` as class attributes, assign the options (the keyword
    arguments of ``__init__``, with their defaults) to ``self``, and raise
    ``ValueError`` in ``__init__`` on a bad option or parent count.

    A term is exactly its ``__dict__``: the parents the base assigns and the
    options each subclass assigns from its own signature. That is what makes
    [`options`][], equality and serialization one line each.

    Attributes
    ----------
    parents : tuple[str, ...]
        Ordered parent names the term depends on. Empty for the bare simple
        intercept ``I()``. For a [`VaryingCoefficient`][] term,
        ``parents[0]`` is the treatment ``t`` and the rest are the effect modifiers;
        every other built-in term's parents all own their edges.
    reads_sources : bool
        Whether a parent of the term may be a source. A joint ``I`` and a
        ``CS`` say yes; ``LS``, ``VC``, an additive ``I`` and a custom term
        by default say no.
    context : tuple[str, ...]
        The source parents, which the flow moves out of ``parents`` on its
        copy of the term; empty in a written spec.
    """

    reads_sources = False
    context: tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs):
        """Refuse a term class without ``name`` (the wire key) or ``module``."""
        super().__init_subclass__(**kwargs)
        for attr in ("name", "module"):
            if attr not in cls.__dict__:
                raise TypeError(f"{cls.__name__}: a Term subclass sets `{attr} = ...`")

    def __init__(self, *parents: str):
        self.parents = tuple(parents)

    def options(self) -> dict:
        """Give everything the term carries, by name, the parents included."""
        return dict(vars(self))

    def acting_options(
        self, ordinal: bool, schema: dict[str, str | int]
    ) -> tuple[str, ...]:
        """Give the options that act on this term, the parents excluded.

        An option acts when setting it changes the model. ``ordinal`` says
        whether the node is ordinal. ``schema`` maps each node name to
        "continuous" or its level count. A subclass overrides this to drop
        the options that cannot act on it.
        """
        return tuple(k for k in self.options() if k != "parents")

    @classmethod
    def from_serialized(cls, parents: tuple[str, ...], options: dict) -> Term:
        """Rebuild a term from its serialized parents and options."""
        return cls(*parents, **options)

    @property
    def classical(self) -> bool:
        """Say whether the exact classical fit (``fit_classical``) handles this term."""
        return False

    def check(self, name: str, spec: dict[str, NodeSpec]) -> None:
        """Check the term against the spec it sits in; nothing to check here.

        A built-in term checks its own arguments in ``__init__``. ``VC``
        checks its treatment and centering rules against the other nodes.
        """

    @property
    def edge_parents(self) -> tuple[str, ...]:
        """The parents that own an edge; every parent, for a plain term."""
        return self.parents

    @property
    def network_parents(self) -> tuple[str, ...]:
        """The parents the term reads through a network; none for a plain term.

        The acting options, the scaling warning of the calibration and the
        ``input_transform`` checks read this. A term that overrides it
        carries ``input_transform``.
        """
        return ()

    def cells(self) -> list[tuple[str, str, bool]]:
        """Give the term's adjacency cells as ``(parent, tag, joint)`` triples.

        The tag is the term's name. ``joint`` says whether the term is one
        network over several parents. The base class sets it when the term has
        more than one parent; a subclass overrides the method where that is
        wrong.
        """
        joint = len(self.parents) > 1
        return [(p, self.name, joint) for p in self.parents]

    def __eq__(self, other):
        """Compare the class and everything the term carries."""
        return type(self) is type(other) and vars(self) == vars(other)

    def __hash__(self):
        """Hash the class and the parents (coarser than ``__eq__``, by design)."""
        return hash((type(self), self.parents))

    def __repr__(self):
        """Name everything the term carries, the parents included.

        The one ``__repr__`` of the term classes: each entry of
        [`options`][] reads as ``name=value``, so a term with a
        keyword-only parent (a ``VC`` treatment) needs no spelling of its own.
        """
        args = [f"{k}={v!r}" for k, v in self.options().items()]
        return f"{self.name}({', '.join(args)})"

    def __add__(self, other: Term) -> list[Term]:
        """Start a plain term list."""
        if isinstance(other, Term):
            return [self, other]
        return NotImplemented

    def __radd__(self, other: list[Term]) -> list[Term]:
        """Extend a term list from the right.

        ``I("a") + CS("b") + LS("c")`` evaluates left to right: the first
        ``+`` gives a list, so the second is ``list + Term`` and lands here.
        """
        if isinstance(other, list):
            return [*other, self]
        return NotImplemented


class Intercept(Term):
    """The intercept term ``I``: the parents reshape the monotone transform.

    Without parents it is the paper's simple intercept **SI**: one free
    parameter vector, the same for every row. With parents it is the complex
    intercept **CI**: the transform parameters become a function of them.
    [`SI`][] and [`CI`][] are the two spellings with their arity checked.

    Parameters
    ----------
    *parents : str
        Parent names. Several parents form one **joint** network (an
        interaction) unless ``allow_interaction=False``. A parent can be a
        source. A joint network with its own ``net`` reads it, as
        ``net(x, *sources)``. The network guide (docs/networks.md) holds the
        rules.
    transform : str | None, optional
        A continuous node's monotone transform: ``"bernstein"``,
        ``"spline"`` or ``"affine"``. ``None``, the default, means the node
        picks ``"bernstein"``; an ordinal node's intercept is the cutpoint
        vector and refuses a transform.
    transform_kwargs : dict | None, optional
        The transform's keyword arguments as one mapping, for example
        ``I(transform="spline", transform_kwargs={"bins": 16})``. This is
        also how a spec YAML and a checkpoint carry them.
    allow_interaction : bool, optional
        ``False`` makes a multi-parent term **additive**: one network per
        parent, their parameter vectors summed in coefficient space. A node
        takes at most one intercept term with parents. Write an additive
        intercept with this flag, not with several intercept terms. Default
        ``True``.

    Other Parameters
    ----------------
    net : type | str, optional
        The network class, or its import path, by default
        [`MLP`][tramdag.networks.MLP]. tramdag builds it as
        ``net(n_in, n_out, **net_kwargs)``; the network guide
        (docs/networks.md) holds the contract.
    net_kwargs : dict | None, optional
        The keyword arguments of ``net``. For ``MLP`` they merge over the
        preset ``{"units": (8, 8), "activation": "relu",
        "batch_norm": False}``; any other class gets them as written.
    input_transform : str | callable | dict | None, optional
        ``"minmax"``, ``"standardize"`` or a callable ``fn(x, train)``
        applied to every continuous network input, or a mapping
        ``{input: transform}`` with one transform per input. ``train`` is
        that column's raw training data, frozen at calibration. A mapping key
        that is an ordinal parent is ignored. A source takes no entry: its
        ``load`` is its transform. ``None``, the default, applies no
        transform. The network guide (docs/networks.md) holds the contract
        of a callable.

    Notes
    -----
    The transform class takes its keywords only through ``transform_kwargs``,
    so a misspelt option is a ``TypeError`` at once. ``module`` is a function,
    so ``staticmethod`` stops it from binding as a method.

    Raises
    ------
    ValueError
        If a term without parents carries ``input_transform``,
        ``allow_interaction=False`` comes with fewer than two parents (an
        interaction to disallow needs two), or a ``net`` path does not
        import.
    TypeError
        If ``net`` is no ``nn.Module`` class.
    """

    name = "I"
    module = staticmethod(intercept_module)

    def __init__(
        self,
        *parents: str,
        transform: str | None = None,
        transform_kwargs: dict | None = None,
        allow_interaction: bool = True,
        net: type | str = MLP,
        net_kwargs: dict | None = None,
        input_transform: object = None,
    ):
        super().__init__(*parents)
        self.transform = transform
        self.transform_kwargs = dict(transform_kwargs or {})
        self.allow_interaction = allow_interaction
        self.net, self.net_kwargs = _network(
            net,
            net_kwargs,
            {"units": (8, 8), "activation": "relu", "batch_norm": False},
        )
        self.input_transform = _checked_input_transform(self, input_transform)
        if not self.parents and self.input_transform is not None:
            raise ValueError(
                "a simple intercept has no network inputs; input_transform= "
                "belongs on CI/CS/VC terms"
            )
        if not self.allow_interaction and len(self.parents) < 2:
            raise ValueError(
                "allow_interaction=False makes a MULTI-parent intercept additive; "
                "with one parent there is no interaction to disallow; drop the "
                "argument"
            )

    def acting_options(
        self, ordinal: bool, schema: dict[str, str | int]
    ) -> tuple[str, ...]:
        """Give the options that act on this intercept.

        An ordinal intercept is the cutpoint vector and takes no transform.
        An intercept without parents has no network. ``allow_interaction``
        acts with two parents or more.
        """
        names = [] if ordinal else ["transform", "transform_kwargs"]
        if self.network_parents:
            names += ["net", "net_kwargs", "input_transform"]
        if len(self.parents) > 1:
            names.append("allow_interaction")
        return tuple(names)

    @property
    def reads_sources(self) -> bool:
        """Say yes for a joint intercept; an additive one has one net per parent."""
        return self.allow_interaction

    @property
    def classical(self) -> bool:
        """Say yes only for ``I()`` without inputs, the simple baseline."""
        return not self.parents and not self.context

    @property
    def network_parents(self) -> tuple[str, ...]:
        """Every parent: a complex intercept reads them through its networks."""
        return self.parents

    def cells(self) -> list[tuple[str, str, bool]]:
        """Tag an intercept edge ``CI``: a cell exists only when it has parents.

        It is joint only when one network reads several parents; an additive
        intercept (``allow_interaction=False``) has one network per parent.
        """
        joint = len(self.parents) > 1 and self.allow_interaction
        return [(p, "CI", joint) for p in self.parents]


class LinearShift(Term):
    r"""The linear shift ``LS``: $\beta x$, one interpretable raw-unit coefficient.

    Parameters
    ----------
    *parents : str
        Exactly one parent name. The weight stays the interpretable
        raw-unit coefficient, so an LS takes no ``input_transform``.

    Raises
    ------
    ValueError
        If the parent count is not one.
    """

    name = "LS"
    module = LinearShiftModule

    def __init__(self, *parents: str):
        super().__init__(*parents)
        if len(self.parents) != 1:
            raise ValueError("LS() takes exactly one parent")

    @property
    def classical(self) -> bool:
        """Say yes: an LS is a classical coefficient."""
        return True


class ComplexShift(Term):
    """The complex shift ``CS``: an additive network ``g(x)`` on the latent scale.

    Parameters
    ----------
    *parents : str
        Parent names, at least one. Several parents feed one joint network;
        ``CS("a") + CS("b")`` are two additive terms instead. A parent can
        be a source, as for [`Intercept`][].

    Other Parameters
    ----------------
    net : type | str, optional
        As for [`Intercept`][].
    net_kwargs : dict | None, optional
        The keyword arguments of ``net``. For ``MLP`` they merge over the
        preset ``{"units": (64, 128, 64), "activation":
        "relu", "batch_norm": False}``; any other class gets them as written.
    input_transform : str | callable | dict | None, optional
        As for [`Intercept`][], over the parents. ``None``, the default,
        applies no transform.

    Raises
    ------
    ValueError
        If no parent is given, or a ``net`` path does not import.
    TypeError
        If ``net`` is no ``nn.Module`` class.
    """

    name = "CS"
    module = ComplexShiftModule
    reads_sources = True

    def __init__(
        self,
        *parents: str,
        net: type | str = MLP,
        net_kwargs: dict | None = None,
        input_transform: object = None,
    ):
        super().__init__(*parents)
        if not self.parents:
            raise ValueError("CS() needs at least one parent")
        self.net, self.net_kwargs = _network(
            net,
            net_kwargs,
            {"units": (64, 128, 64), "activation": "relu", "batch_norm": False},
        )
        self.input_transform = _checked_input_transform(self, input_transform)

    def acting_options(
        self, ordinal: bool, schema: dict[str, str | int]
    ) -> tuple[str, ...]:
        """Give the options that act; ``input_transform`` needs a continuous parent."""
        names = super().acting_options(ordinal, schema)
        if any(schema.get(p) == "continuous" for p in self.network_parents):
            return names
        return tuple(k for k in names if k != "input_transform")

    @property
    def network_parents(self) -> tuple[str, ...]:
        """Every parent: the network reads them all."""
        return self.parents


class VaryingCoefficient(Term):
    r"""The varying-coefficient shift ``VC``: $(\beta_0 + b_\Theta(\text{mod}))\, x_t$.

    $b_\Theta$ is a small network whose weights carry the L2 ``penalty``;
    ``beta0`` is not penalized. The network's output is zero-initialized and
    re-centered to mean zero over the training rows after the fit, so
    ``beta0`` is the main effect. Read the fitted effect out with
    [`varying_coefficients`][tramdag.flow.CausalFlowDAG.varying_coefficients].
    Only ``t`` owns its edge, so the treatment leads the parents; the modifiers may also
    appear in the node's other terms.
    ``docs/varying-coefficients.md`` is the guide.

    Parameters
    ----------
    *modifiers : str
        The effect modifiers, the covariates that enter $b_\Theta$.
        Empty means a constant effect.
    t : str
        The treatment (required keyword). Must be a continuous node or a
        binary (2-level) ordinal node. The term is linear in ``x_t``.

    Other Parameters
    ----------------
    penalty : float, optional
        L2 weight on the $b_\Theta$ weights, on the total-NLL scale, by
        default 1.0. Must be >= 0.
    propensity : str | None, optional
        The training-frame column holding the out-of-fold propensities
        $P(t = 1 \mid \mathrm{pa}_t)$ per row, by default ``None`` (no
        centering). With a column the regressor becomes
        $\beta(x)\,(x_t - \hat e(\mathrm{pa}_t))$. Training reads the column as
        frozen data; every query after the fit recomputes $\hat e$ from the
        flow's own treatment node. Requires a binary ordinal ``t``.
    net : type | str, optional
        As for [`Intercept`][], the network of $b_\Theta$. It needs a
        ``zero_output()`` method; ``MLP`` has one.
    net_kwargs : dict | None, optional
        The keyword arguments of ``net``. For ``MLP`` they merge over the
        preset ``{"units": (16,), "activation": "relu",
        "batch_norm": False}``; any other class gets them as written.
    input_transform : str | callable | dict | None, optional
        As for [`Intercept`][], over the modifiers. ``None``, the default,
        applies no transform.

    Raises
    ------
    ValueError
        If ``t`` is also a modifier, ``penalty`` is negative, or a ``net``
        path does not import.
    TypeError
        If ``propensity`` is neither a string nor None, or ``net`` is no
        ``nn.Module`` class.
    """

    name = "VC"
    module = VaryingCoefficientModule

    def __init__(
        self,
        *modifiers: str,
        t: str,
        penalty: float = 1.0,
        propensity: str | None = None,
        net: type | str = MLP,
        net_kwargs: dict | None = None,
        input_transform: object = None,
    ):
        if penalty < 0:
            raise ValueError(f"VC(): penalty must be >= 0, got {penalty!r}")
        if propensity is not None and not isinstance(propensity, str):
            raise TypeError(
                "VC(): propensity= names the propensity COLUMN of the training "
                "frame (out-of-fold P(t=1|pa_t) per row), or is None; got "
                f"{propensity!r}. Cross-fit the propensities outside, merge them "
                "as a column and pass propensity='<column>'."
            )
        super().__init__(t, *modifiers)
        self.penalty = float(penalty)
        self.propensity = propensity
        self.net, self.net_kwargs = _network(
            net, net_kwargs, {"units": (16,), "activation": "relu", "batch_norm": False}
        )
        self.input_transform = _checked_input_transform(self, input_transform)
        if t in modifiers:
            raise ValueError(
                f"VC(): {t!r} cannot be both the treatment (t) and a modifier"
            )

    def acting_options(
        self, ordinal: bool, schema: dict[str, str | int]
    ) -> tuple[str, ...]:
        """Give the options that act, ``input_transform`` over a continuous modifier."""
        names = super().acting_options(ordinal, schema)
        if any(schema.get(p) == "continuous" for p in self.network_parents):
            return names
        return tuple(k for k in names if k != "input_transform")

    @classmethod
    def from_serialized(cls, parents: tuple[str, ...], options: dict) -> Term:
        """Rebuild from the serialized parents: the treatment comes first."""
        return cls(*parents[1:], t=parents[0], **options)

    def check(self, name: str, spec: dict[str, NodeSpec]) -> None:
        """Check the treatment and the centering against the spec.

        Raises
        ------
        ValueError
            If the centering column collides with a node, the treatment is a
            multi-level ordinal, or centering meets a continuous or an
            itself-centered treatment.
        """
        t = self.parents[0]
        t_node = spec[t]
        if self.propensity and self.propensity in spec:
            raise ValueError(
                f"node {name!r}: the propensity column {self.propensity!r} "
                "collides with a node name"
            )
        if t_node.kind == "ordinal" and t_node.levels != 2:
            raise ValueError(
                f"node {name!r}: VC treatment {t!r} is ordinal with "
                f"{t_node.levels} levels. Only a 2-level (binary) ordinal "
                "treatment is supported."
            )
        if self.propensity and t_node.kind != "ordinal":
            raise ValueError(
                f"node {name!r}: VC(propensity=...) needs a binary ordinal "
                f"treatment, and {t!r} is continuous"
            )
        if self.propensity and any(
            isinstance(term, VaryingCoefficient) and term.propensity
            for term in t_node.terms
        ):
            raise ValueError(
                f"node {name!r}: treatment {t!r} carries a centered VC term "
                "itself; chained centering is not supported"
            )

    @property
    def edge_parents(self) -> tuple[str, ...]:
        """Only the treatment owns an edge; the modifiers may repeat elsewhere."""
        return self.parents[:1]

    @property
    def network_parents(self) -> tuple[str, ...]:
        """The modifiers: the treatment enters linearly, outside the network."""
        return self.parents[1:]

    def cells(self) -> list[tuple[str, str, bool]]:
        """Tag the treatment cell ``VC`` and the modifiers ``VCm``; never joint."""
        t, mods = self.parents[0], self.parents[1:]
        return [(t, "VC", False)] + [(p, "VCm", False) for p in mods]


class ContinuousNode:
    """Continuous variable, modelled by a monotone 1-D transform + shifts.

    Parameters
    ----------
    terms : Term | list[Term] | None, optional
        The additive formula for ``h``: a ``+`` sum of terms or a single
        term. ``None`` (default) is a root node. The
        class of the monotone transform is chosen on the intercept term,
        ``I(..., transform="spline")``; the default is ``"bernstein"``. The
        arguments of the transform class go in
        ``transform_kwargs={...}``. If they are wrong, that class says so; this
        layer does not second-guess it.

    Raises
    ------
    TypeError
        If a formula entry is not a term.
    ValueError
        If the formula has more than one intercept term, or the intercept
        is not first.
    """

    kind = "continuous"

    def __init__(self, terms=None):
        self.terms = _normalize_terms(terms)
        intercept = self.terms[0]
        self.transform = intercept.transform or DEFAULT_TRANSFORM
        self.transform_kwargs = dict(intercept.transform_kwargs)

    def __repr__(self):
        """Show the terms and the transform."""
        return f"ContinuousNode({self.terms!r}, transform={self.transform!r})"

    def __eq__(self, other):
        """Compare the terms; the transform is derived from them."""
        return isinstance(other, ContinuousNode) and self.terms == other.terms

    def __hash__(self):
        """Hash what ``__eq__`` compares, so nodes work in sets and as keys."""
        return hash((self.kind, tuple(self.terms)))


class OrdinalNode:
    """Ordinal variable with ``levels`` ordered classes, stored 0 to levels-1.

    An ordered logit models it: increasing cutpoints plus the shift terms.

    Parameters
    ----------
    levels : int
        Number of ordered classes.
    terms : Term | list[Term] | None, optional
        The additive formula, as for [`ContinuousNode`][], by default
        ``None``.

    Raises
    ------
    ValueError
        If ``levels`` is below 2, the intercept names a transform, or the
        formula breaks a rule of [`ContinuousNode`][].
    TypeError
        If a formula entry is not a term.
    """

    kind = "ordinal"

    def __init__(self, levels: int, terms=None):
        self.levels = int(levels)
        if self.levels < 2:
            raise ValueError(f"OrdinalNode(levels=) must be >= 2, got {self.levels!r}")
        self.terms = _normalize_terms(terms)
        intercept = self.terms[0]
        if intercept.transform or intercept.transform_kwargs:
            raise ValueError(
                "I(transform=...) is for continuous nodes. An ordinal node's "
                "intercept is the cutpoint vector, it has no transform to choose."
            )

    def __repr__(self):
        """Show the levels and the terms."""
        return f"OrdinalNode({self.levels}, {self.terms!r})"

    def __eq__(self, other):
        """Compare levels and terms."""
        return (
            isinstance(other, OrdinalNode)
            and self.levels == other.levels
            and self.terms == other.terms
        )

    def __hash__(self):
        """Hash what ``__eq__`` compares, so nodes work in sets and as keys."""
        return hash((self.kind, self.levels, tuple(self.terms)))


# %% alias -----------------------------------------------------------------------------
NodeSpec = ContinuousNode | OrdinalNode

I = Intercept  # noqa: E741 - ambiguous only out of context
LS = LinearShift
CS = ComplexShift
VC = VaryingCoefficient
