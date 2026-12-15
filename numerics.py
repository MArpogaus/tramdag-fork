"""Seeded fingerprint of tramdag at a given src path: python numerics.py SRC OUT."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])

import numpy as np
import pandas as pd
import torch
import yaml

import tramdag as td
from tramdag import spec_from_dict
from tramdag.nodes import Node

assert td.__file__.startswith(sys.argv[1]), td.__file__
torch.set_num_threads(1)
SCRATCH = Path(sys.argv[2]).parent
OUT = {}


def frame(spec, n, seed):
    rng = np.random.default_rng(seed)
    cols = {}
    for name, node in spec.items():
        if node.kind == "source":
            cols[name] = rng.integers(0, 20, n)
        elif node.kind == "ordinal":
            cols[name] = rng.integers(0, node.levels, n)
        else:
            cols[name] = rng.normal(size=n) * 2 + 1
    return pd.DataFrame(cols)


def record(tag, spec, flow_kwargs=None, marginal_init=False, lr=0.004):
    flow_kwargs = flow_kwargs or {"seed": 0}
    flow = td.CausalFlowDAG(spec, **flow_kwargs)
    OUT[f"{tag}/init"] = {k: v.clone() for k, v in flow.state_dict().items()}
    df = frame(spec, 300, 1)
    flow.fit(df, epochs=3, batch_size=128, seed=0, learning_rate=lr,
             marginal_init=marginal_init)
    OUT[f"{tag}/fit"] = {k: v.clone() for k, v in flow.state_dict().items()}
    OUT[f"{tag}/logp"] = torch.as_tensor(np.asarray(flow.log_prob(df)))
    s = flow.sample(50, seed=3) if "source" not in {n.kind for n in spec.values()} else None
    if s is not None:
        OUT[f"{tag}/sample"] = torch.as_tensor(s.to_numpy())
    OUT[f"{tag}/abduct"] = torch.as_tensor(flow.abduct(df, seed=0).to_numpy())
    for name, node in spec.items():
        for t in getattr(node, "terms", ()):
            if t.name in ("I", "CI") and t.parents:
                r = flow.intercept_contributions(df, name)
                OUT[f"{tag}/ic/{name}/base"] = torch.as_tensor(r["baseline"])
                for p, v in r["contributions"].items():
                    OUT[f"{tag}/ic/{name}/{p}"] = torch.as_tensor(v)
            if t.name == "VC":
                OUT[f"{tag}/vc/{name}"] = torch.as_tensor(
                    flow.varying_coefficients(df, name)
                )
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        flow.save(Path(d) / "f.pt")
        back = td.CausalFlowDAG.load(Path(d) / "f.pt")
        assert back.spec == flow.spec
        assert np.array_equal(back.log_prob(df), flow.log_prob(df)), tag
        last = "x" if tag == "source" else list(flow.nodes)[-1]
        flow.nodes[last].save(Path(d) / "n.pt")
        nb = Node.load(Path(d) / "n.pt")
        assert all(torch.equal(a, b) for a, b in zip(
            nb.state_dict().values(), flow.nodes[last].state_dict().values()))
        assert nb.meta == torch.load(Path(d) / "n.pt", weights_only=False)["meta"]
        assert back.meta == torch.load(Path(d) / "f.pt", weights_only=False)["meta"]


smoke = {
    "ls_chain": {"x1": td.ContinuousNode(), "x2": td.ContinuousNode(td.LS("x1")),
                 "t": td.OrdinalNode(2, td.LS("x1") + td.LS("x2")),
                 "y": td.OrdinalNode(4, td.LS("x1") + td.LS("x2") + td.LS("t"))},
    "flexible": {"x1": td.ContinuousNode(), "x2": td.ContinuousNode(td.CI("x1")),
                 "x3": td.ContinuousNode(td.SI(transform="spline") + td.CS("x1", "x2"))},
    "vc": {"X1": td.ContinuousNode(), "T": td.OrdinalNode(2, td.LS("X1")),
           "Y": td.ContinuousNode(td.CS("X1") + td.VC("X1", t="T"))},
    "additive_ci": {"a": td.ContinuousNode(), "b": td.ContinuousNode(),
                    "y": td.ContinuousNode(td.CI("a", "b", allow_interaction=False))},
}
for k, s in smoke.items():
    record(f"smoke/{k}", s)

# wire-built specs with net_kwargs, input transforms, VC with modifiers
wire = {
    "a": {"kind": "continuous", "terms": [{"term": "I", "parents": [], "options": {}}]},
    "k": {"kind": "ordinal", "levels": 3, "terms": [{"term": "I", "parents": [], "options": {}}]},
    "b": {"kind": "continuous", "terms": [{"term": "I", "parents": [], "options": {}}]},
    "m": {"kind": "ordinal", "levels": 3, "terms": [{"term": "I", "parents": [], "options": {}}]},
    "t": {"kind": "ordinal", "levels": 2, "terms": [{"term": "LS", "parents": ["a"], "options": {}}]},
    "y": {"kind": "continuous", "terms": [
        {"term": "I", "parents": ["a", "k"], "options": {"net_kwargs": {"units": [4]},
                                                      "input_transform": "standardize",
                                                      "allow_interaction": False}},
        {"term": "CS", "parents": ["b", "m"], "options": {"net_kwargs": {"units": [5], "batch_norm": True},
                                                       "input_transform": {"b": "minmax"}}},
        {"term": "VC", "parents": ["t", "a", "k"], "options": {"net_kwargs": {"units": [3]},
                                                             "input_transform": "minmax"}},
    ]},
}
record("wire/mixed", spec_from_dict(wire))

for f in sorted((Path(sys.argv[1]).parent / "experiments").glob("*.yaml")):
    for k, c in yaml.safe_load(f.read_text())["variants"].items():
        record(f"exp/{f.stem}/{k}", spec_from_dict(c["spec"]), c["flow_kwargs"],
               c["marginal_init"], c["learning_rate"])

rng = np.random.default_rng(0)
np.save(SCRATCH / "images.npy", rng.normal(size=(20, 6, 6)).astype(np.float32))
src_wire = {
    "img": {"kind": "source", "source": "ImageSourceNode",
            "options": {"data_path": str(SCRATCH / "images.npy")}},
    "x": {"kind": "continuous", "terms": [{"term": "I", "parents": [], "options": {}}]},
    "y": {"kind": "continuous", "terms": [
        {"term": "I", "parents": ["x", "img"], "options": {
            "net": "tramdag.networks.CNN", "net_kwargs": {"channels": [2]},
            "input_transform": "minmax"}},
    ]},
    "w": {"kind": "continuous", "terms": [
        {"term": "I", "parents": [], "options": {}},
        {"term": "CS", "parents": ["x", "img"], "options": {
            "net": "tramdag.networks.CNN", "net_kwargs": {"channels": [3]},
            "input_transform": "standardize"}},
    ]},
    "z": {"kind": "ordinal", "levels": 3, "terms": [
        {"term": "I", "parents": [], "options": {}},
        {"term": "CS", "parents": ["img"], "options": {"net": "tramdag.networks.CNN"}},
        {"term": "LS", "parents": ["y"], "options": {}},
    ]},
}
record("source", spec_from_dict(src_wire))

torch.save(OUT, sys.argv[2])
print(len(OUT), "entries")
