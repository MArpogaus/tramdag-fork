"""Custom terms: the two-class term contract.

A new network is a ``net=`` class (``tests/test_networks.py``). A new term
behavior takes one of two extension paths. A shift is a ``tramdag.Term``
subclass (its options and checks) whose ``module`` is a
``tramdag.modules.ShiftModule`` subclass. An intercept is a
``tramdag.Intercept`` subclass whose ``module`` is a
``tramdag.modules.InterceptModule`` subclass. A checkpoint carries the term's
own import path, so loading a custom spec imports it from there.
"""

# %% imports ---------------------------------------------------------------------------
from typing import ClassVar

import numpy as np
import pytest
import torch
from torch import nn

from tramdag import CausalFlowDAG, ContinuousNode, Intercept, Term, spec_from_dict
from tramdag.modules import ComplexShiftModule, InterceptModule, ShiftModule
from tramdag.networks import MLP


# %% private functions -----------------------------------------------------------------
def _two_node(term):
    return {"x1": ContinuousNode(), "x2": ContinuousNode([term])}


# %% public functions ------------------------------------------------------------------


def test_custom_term_builds_fits_and_round_trips(ls_chain, tmp_path):
    """A Term subclass naming its ShiftModule is a whole term:
    it validates, builds, fits, serializes by name and loads back.
    """
    df = ls_chain["draw"](600, 0)[["x1", "x2"]]
    term = SLS("x1", scale=3.0)
    assert term.module is _ScaledLS
    assert term.name == "SLS"
    assert repr(term) == "SLS(parents=('x1',), scale=3.0)"
    with pytest.raises(ValueError, match="exactly one parent"):
        SLS("x1", "x2")
    with pytest.raises(TypeError, match="unexpected keyword argument 'scael'"):
        SLS("x1", scael=3.0)
    flow = CausalFlowDAG(_two_node(term), seed=0)
    flow.fit(df, epochs=10, batch_size=200, learning_rate=1e-1, seed=0)
    assert float(flow.nodes["x2"].shifts["x1"].w) != 0.0
    flow.save(tmp_path / "m.pt")
    loaded = CausalFlowDAG.load(tmp_path / "m.pt")
    assert loaded.spec == flow.spec
    assert np.array_equal(loaded.log_prob(df), flow.log_prob(df))


def test_custom_intercept_builds_fits_and_round_trips(ls_chain, tmp_path):
    """An Intercept subclass naming its InterceptModule takes the intercept
    slot: it fits, serializes by its import path and loads back.
    """
    df = ls_chain["draw"](600, 0)[["x1", "x2"]]
    spec = {"x1": ContinuousNode(), "x2": ContinuousNode([SCI(scale=2.0)])}
    flow = CausalFlowDAG(spec, seed=0)
    assert isinstance(flow.nodes["x2"].intercept, _ScaledIntercept)
    flow.fit(df, epochs=10, batch_size=200, learning_rate=1e-1, seed=0)
    assert float(flow.nodes["x2"].intercept.theta.abs().sum()) > 0.0
    flow.save(tmp_path / "m.pt")
    loaded = CausalFlowDAG.load(tmp_path / "m.pt")
    assert loaded.spec == flow.spec
    assert np.array_equal(loaded.log_prob(df), flow.log_prob(df))


def test_unknown_term_and_orphan_term_fail_by_name():
    """A serialized term name no class carries, and a term class no module
    builds, both say what to define.
    """
    d = {
        "x1": {"kind": "continuous", "terms": []},
        "x2": {
            "kind": "continuous",
            "terms": [{"term": "NOPE", "parents": ["x1"], "options": {}}],
        },
    }
    with pytest.raises(ValueError, match="unknown term 'NOPE'"):
        spec_from_dict(d)
    with pytest.raises(TypeError, match="sets `name"):

        class Nameless(Term):
            module = _ScaledLS

    with pytest.raises(TypeError, match="sets `module"):

        class Orphan(Term):
            name = "Orphan"


def test_custom_term_with_a_net_string_option_round_trips(ls_chain, tmp_path):
    """Only a class ``net`` becomes an import path; a string option stays."""
    df = ls_chain["draw"](100, 0)[["x1", "x2"]]
    flow = CausalFlowDAG(_two_node(NETOPT("x1")), seed=0)
    flow.save(tmp_path / "m.pt")
    loaded = CausalFlowDAG.load(tmp_path / "m.pt")
    assert loaded.spec == flow.spec
    assert loaded.spec["x2"].terms[1].net == "small"
    assert np.array_equal(loaded.log_prob(df), flow.log_prob(df))


def test_custom_term_with_its_own_context_option_builds():
    """A custom term may name an option ``context``; only the copies of ``I``
    and ``CS`` that read sources fill it with columns.
    """
    flow = CausalFlowDAG(_two_node(CTXOPT("x1")), seed=0)
    assert flow.spec["x2"].terms[1].context is None


def test_custom_regularizer_joins_the_loss(ls_chain):
    """Fit adds regularizer()/n — the hook, not VC's internals."""
    df = ls_chain["draw"](300, 0)[["x1", "x2"]]
    flow = CausalFlowDAG(_two_node(PEN("x1")), seed=0)
    flow.fit(df, epochs=2, batch_size=150, seed=0)
    assert flow.nodes["x2"].shifts["x1"].calls >= 4


def test_seeded_fit_repeats_a_dropout_term(ls_chain):
    """A seeded fit draws a term's dropout masks from its own stream, so two
    seeded fits give the same weights, per node and joint.
    """
    df = ls_chain["draw"](300, 0)[["x1", "x2"]]
    fits = [
        lambda f: f.fit(df, epochs=3, batch_size=50, seed=4),
        lambda f: f.fit_jointly(df, epochs=3, batch_size=50, seed=4),
    ]
    for fit in fits:
        states = []
        for _ in range(2):
            flow = CausalFlowDAG(_two_node(DROP("x1")), seed=0)
            fit(flow)
            states.append(flow.state_dict())
        for k, v in states[0].items():
            assert torch.equal(v, states[1][k]), k


def test_custom_network_term_assigns_its_network_through_the_contract():
    """A custom term with a network calls ``assign_network``; a term class
    without ``net_preset`` hears what to set.
    """
    term = NETCS("x1", units=(2,))
    assert term.net_kwargs == {"units": (2,), "activation": "relu", "batch_norm": False}
    flow = CausalFlowDAG(_two_node(term), seed=0)
    assert isinstance(flow.nodes["x2"].shifts["x1"].net, MLP)
    with pytest.raises(TypeError, match="sets the class attribute net_preset"):
        NOPRESET("x1")


# %% private classes -------------------------------------------------------------------
class _ScaledLS(ShiftModule):
    def __init__(self, term, schema):
        nn.Module.__init__(self)
        self.scale = term.scale
        self.w = nn.Parameter(torch.zeros(()))
        self.key = term.parents[0]
        self.parents = tuple(term.parents)

    def shift_value(self, node, feats):
        return self.scale * self.w * feats[self.parents[0]][:, 0]


class SLS(Term):
    """A minimal custom term: ``w * x`` with a fixed scale option."""

    name = "SLS"
    module = _ScaledLS

    def __init__(self, *parents, scale: float = 1.0):
        super().__init__(*parents)
        self.scale = scale
        if len(self.parents) != 1:
            raise ValueError("SLS() takes exactly one parent.")


class NETOPT(Term):
    """A custom term whose own ``net`` option is a plain string."""

    name = "NETOPT"
    module = _ScaledLS
    scale = 1.0

    def __init__(self, *parents, net: str = "small"):
        super().__init__(*parents)
        self.net = net


class CTXOPT(Term):
    """A custom term whose own ``context`` option is not a column list."""

    name = "CTXOPT"
    module = _ScaledLS
    scale = 1.0

    def __init__(self, *parents, context=None):
        super().__init__(*parents)
        self.context = context


class _PenShift(ShiftModule):
    def __init__(self, term, schema):
        nn.Module.__init__(self)
        self.w = nn.Parameter(torch.zeros(()))
        self.calls = 0
        self.key = term.parents[0]
        self.parents = tuple(term.parents)

    def shift_value(self, node, feats):
        return self.w * feats[self.parents[0]][:, 0]

    def regularizer(self):
        self.calls += 1
        return self.w**2


class PEN(Term):
    """A custom penalized term: the regularizer hook must reach the loss."""

    name = "PEN"
    module = _PenShift


class _DropShift(ShiftModule):
    def __init__(self, term, schema):
        nn.Module.__init__(self)
        self.net = nn.Sequential(nn.Linear(1, 8), nn.Dropout(0.5), nn.Linear(8, 1))
        self.key = term.parents[0]
        self.parents = tuple(term.parents)

    def shift_value(self, node, feats):
        return self.net(feats[self.parents[0]]).squeeze(-1)


class DROP(Term):
    """A custom term with dropout: a seeded fit must repeat its masks."""

    name = "DROP"
    module = _DropShift


class _ScaledIntercept(InterceptModule):
    def __init__(self, term, schema, n_params):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(n_params))
        self.scale = term.scale
        self.groups, self.ci_parents = [], []

    def theta_value(self, node, feats, n):
        return (self.scale * self.theta).unsqueeze(0).expand(n, -1)


class SCI(Intercept):
    """A custom intercept: a free theta times a fixed scale."""

    name = "SCI"
    module = _ScaledIntercept

    def __init__(self, *parents, scale: float = 1.0, **options):
        super().__init__(*parents, **options)
        self.scale = scale


class NETCS(Term):
    """A custom term with a network, built through the public contract."""

    name = "NETCS"
    module = ComplexShiftModule
    net_preset: ClassVar[dict] = {
        "units": (4,),
        "activation": "relu",
        "batch_norm": False,
    }

    def __init__(self, *parents, net=MLP, input_transform=None, **net_kwargs):
        super().__init__(*parents)
        self.assign_network(net, net_kwargs, input_transform)


class NOPRESET(NETCS):
    """A custom term with a network that forgets its ``net_preset``."""

    name = "NOPRESET"
    module = ComplexShiftModule
    net_preset = None
