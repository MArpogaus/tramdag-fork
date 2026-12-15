# Audit decisions (lead, 2026-12-14; user delegated: "come back after
# refactor and reviews are done")

Policy: accept every finding that makes the code clearly simpler, also
when it changes a private or public signature (pre-1.0, the user asked
for a clean rewrite). Verify each finding before you change code; skip
it with a reason when it is wrong. Test call forms may follow; a test
whose subject is removed may go; every changed or removed test goes on
the list for the co-owner. Numerics stay bit-identical except where
named below.

Accepted: all pure findings of A, B, C, and these api findings:
A1, A2, A5, A7 (one error policy: let Python's TypeError through, as
for terms), A14, A16, A17, A22; B1, B2, B3, B4, B6, B7, B8, B9, B11,
B12, B13, B15, B16, B19, B22-B25; C1 (NaN val rows, keys at init;
check experiments/ and notebooks for val_epoch readers), C2, C5, C6,
C7 (list[Callback] only; keep the per-node dict), C8, C9-C33 where they
simplify.

Accepted with a numerics change (record why in the commit; within the
replication bounds): B5 (float64 calibration stats; test that fails
without it), B10 (plain init rule: re-draw every MLP linear and the LS
weight).

Kept / rejected:
- A24 keep the MLP-source refusal (a clear error at spec time; without
  it a bare forward() error at fit time).
- A27 no shared dunder base across modules.
- B17 no merge of the intercept modules: it moves state-dict paths and
  breaks rc4 checkpoints for little gain.
- B21 keep the shift order: it guards the last bits of every model.
- B26 public method names stay (style rule: public names keep theirs).
- FitMixin and ReadoutsMixin stay (flow.py would pass the 1250 cap).

## After phase A (HEAD 827f6f0)
- Phase A done (12 commits, bit-identical, 7612f8e). Lead fixed the demo
  notebook divergence that c602351 caused (827f6f0: units=(8, 8)).
- SI(net=X) ignoring net: accepted (rare; a sentinel is special treatment).
