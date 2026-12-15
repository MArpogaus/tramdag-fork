"""Compare two fingerprints bit for bit: python compare.py A B."""
import sys
import torch

a, b = (torch.load(p, weights_only=False) for p in sys.argv[1:3])
assert a.keys() == b.keys(), set(a) ^ set(b)
bad = 0
for k in a:
    x, y = a[k], b[k]
    if isinstance(x, dict):
        assert x.keys() == y.keys(), (k, set(x) ^ set(y))
        diff = [n for n in x if not torch.equal(x[n], y[n])]
    else:
        diff = [] if torch.equal(x, y) else ["value"]
    if diff:
        bad += 1
        print("DIFF", k, diff[:3])
print(f"{len(a)} entries, {bad} differ")
