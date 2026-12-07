# N-21 lineage semantics prediction

Status: frozen before the first build. This text is not to be edited after execution begins.

## Model

`Lineage.lean` is a parallel semantics. `ValL.d` records the operands or moved value followed by the current instruction origin; it never appends `St.pc`. `jz` and `jnz` use the condition only to select control. `Labels.lean` never reads `St.pc`, so the existing lower-bound invariant should transfer through the lineage semantics.

## Predictions

- **P1 — proof-diff cases:** HELD if the lineage preservation argument differs from the `LabelsSound`-style cases only where `Step.lean` mentions `s.pc`: `tag`, every primitive result using `q`, `lit`, the `str` reference/length pair, call-created locals, and a nonempty `getb` read. `jz`/`jnz` change control only and do not add a lineage origin.
- **P2 — axioms:** HELD if `#print axioms` for every new theorem and for `labels_sound` is exactly `[propext, Classical.choice, Quot.sound]`; any `sorry` or new `axiom` is BLOCKED.
- **P3 — completeness and v2 equality:** HELD if `completeness_M = 100%` and `completeness_L = 100%` for every program with a nonzero truth denominator, and the per-slot truth equals the v2 Codex tracer truth on all 159 keys in `measurements.details.tsv`.
- **P4 — W10 checker boundary:** HELD if W10 still has `CHECKPROG = false`; W10 measurements are reported as uncovered by `labels_sound_lineage`, not folded into its theorem coverage.
- **P5 — cost estimate:** HELD if the new Lean implementation and proof are approximately 850 lines and the Slurm run takes approximately 15 minutes wall time (within a factor of two); the measured values will be reported exactly.

## Required domain

Sensor returns `{0,9,10}`, explicit parameter values `{0,1,2}`, and `getb` streams `{0}`, `{1}`, `{2}`. The comparison target is the immutable v2 Codex artifact at `/var/lib/cephfs-slurm/training/claude/n21-occupancy-v2-codex/job-35776/measurements.details.tsv`.

