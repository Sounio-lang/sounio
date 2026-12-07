# N-21 lineage semantics v2 prediction

Status: FROZEN before the first v2 code build. This file is new; the v1
prediction remains unchanged and is not edited.

## Model

`ValL` is `{w : Nat, p : Prov, d : Prov}`. The `w` and `p` fields
mirror `Step` exactly, including `St.pc`, `Phys.conf`, and epistemic
primitives. `d` is data-only lineage: it never reads `St.pc`, and no
instruction reads `d`. Erasure drops only `d`.

## Predictions

- **P1 — simulation:** HELD if erasing `d` from `runL` agrees with `run`
  for every `n`, arbitrary `Phys`, and every result/state component.
- **P2 — axioms:** HELD if every new theorem and the unchanged
  `labels_sound` prints exactly `[propext, Classical.choice, Quot.sound]`
  (or a new theorem that is definitionally trivial prints a subset), with no
  `sorry` or new `axiom`.
- **P3 — instrumentation:** HELD if all positive-truth M and L completeness
  values are 100% and the per-slot truth agrees with the v2 Codex artifact
  on all 182 rows. The frozen 159-key count remains an anomaly to report,
  not a reason to discard the 182-row file.
- **P4 — checker boundary:** HELD if W10 still has `CHECKPROG = false` and
  is reported outside theorem coverage.
- **P5 — cost:** estimated 900 new Lean lines and about 15 minutes of Slurm
  wall time.

## Domain and comparison

Use the real Asm1Examples Progs W1, W4, W5, W7, W10, EMPTYISH, and UNSIGNED;
sensor values `{0,9,10}`, explicit parameters `{0,1,2}`, and getb streams
`{0}`, `{1}`, `{2}`. Compare against
`/var/lib/cephfs-slurm/training/claude/n21-occupancy-v2-codex/job-35776/measurements.details.tsv`.
The file currently has 182 data rows; the prior 159-key statement must be
reported as a count mismatch.

## Known precision limit

Data-only lineage is predicted to be a sound lower bound but imprecise for
selection by a measured value: `table[index(sensor)]` can have lineage
`{literal}`. This is a precision limit, not a soundness defect.

