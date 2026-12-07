# N-21 Lineage Semantics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a parallel lineage-carrying Sporos semantics, prove its simulation and label soundness, and execute the frozen N-21 instrument against the v2 slot truth.

**Architecture:** `formal/Sporos/Lineage.lean` owns `ValL`, `StL`, `stepL`, `runL`, the erasure observation relation, and the lineage soundness bridge. The existing semantics and `labels_sound` remain untouched. A committed Lean `#eval` instrument records concrete lineage intersections per `(word, pc, area, index)` and a self-contained Slurm script builds/checks the commit and writes the receipt/artifact hashes.

**Tech Stack:** Lean 4.33.0, Lake, Sporos reference semantics, `#eval`, Slurm `cpu-hpc`/QOS `normal`, CephFS artifacts.

**Spec:** User-provided N-21 brief, with design recorded in `docs/superpowers/specs/2026-12-07-n21-lineage-semantics-design.md`.

## Global Constraints

- Do not change `Val`, `Val.p`, `St.pc`, `Phys.conf`, `Step`, `Labels`, `labels_sound`, or any `Dag*` file.
- The frozen prediction must be present in `claude/research/2026-12-07-n21-lineage-prediction.md` and the `.sbatch` header before the first build and never edited afterward.
- All new `.lean` files are checked with Lean; full builds run through the specified Slurm script.
- Slurm uses `cpu-hpc`, QOS `normal`, no GRES/nodelist, the specified excludes, at most 96G, node-local `/tmp/<job>-$SLURM_JOB_ID`, and Lean 4.33.0 from `/orangefs/training/claude/n01-lean-4.33.0/`.
- Commits use the requested command-local identity and `-s`; only `feat/n21-lineage-semantics` may be pushed; no PRs or issues.
- Reports distinguish `OBSERVED`, `ESTABLISHED`, and `NOT ESTABLISHED`; a failed prediction is classified as an anomaly.

## Review Focus

- A branch must not alter lineage: prove `jz`/`jnz` only change control and consume the condition.
- Memory and tables must preserve word values and lineage contributions under the same bounds/errors as `Step`.
- The erasure theorem must compare `StL` to `St` observationally rather than falsely claiming equality of `St.pc` or `Val.p`.
- W10's `checkProg = false` must not be used to claim theorem coverage.
- Empty truth denominators and analyzer-only slots must be reported separately from completeness failures.

### Task 1: Freeze design and prediction artifacts

**Files:**
- Create: `docs/superpowers/specs/2026-12-07-n21-lineage-semantics-design.md`
- Create: `docs/superpowers/plans/2026-12-07-n21-lineage-semantics.md`
- Create: `claude/research/2026-12-07-n21-lineage-prediction.md`
- Create: `claude/research/2026-12-07-n21-lineage.sbatch`

**Interfaces:**
- Produces the frozen prediction text and the execution contract consumed by Tasks 2–4.

- [x] Record the base SHA and the empty four-file diff from `3e4df3fdc`.
- [x] Write the design and implementation plan with the selected canonical-erasure approach.
- [x] Freeze P1–P5 before any compiler build.
- [ ] Verify the prediction file and sbatch header contain the same P1–P5 text and the required domain.

### Task 2: Implement parallel lineage semantics and simulation

**Files:**
- Create: `formal/Sporos/Lineage.lean`

**Interfaces:**
- Consumes: `Sporos.Core`, `Sporos.Step`, `Sporos.Run`.
- Produces: `ValL`, `StL`, `ResL`, `initL`, `stepL`, `runL`, a canonical erasure/observation relation, and an all-fuel theorem stating agreement of words, stack shapes, frames/control, memory words, output bytes, and errors.

- [ ] Write the first compile gate for the new module and make it fail before the module exists.
- [ ] Define the lineage value/state/result types and initialization without changing existing Sporos types.
- [ ] Mirror `execPrim` and `step` instruction by instruction; use operand lineage plus `[o]`, `[oi]` for consumed input, `[o]` for literals, moved lineage plus `[o]` for shuffles/locals/aux moves, and no lineage mutation in conditional branches.
- [ ] Define `runL` and the canonical erasure/observation predicates.
- [ ] Prove the one-step simulation and the all-`n` `runL`/`run` observation agreement, including halt/fail cases.
- [ ] Compile the module with the repository Lean toolchain and record the exact output.

### Task 3: Prove lineage label soundness and inspect axioms

**Files:**
- Modify: `formal/Sporos/Lineage.lean`

**Interfaces:**
- Consumes: Task 2's all-step observation theorem and the existing `LabelsSound` definitions/lemmas.
- Produces: `labels_sound_lineage` with the same hypotheses as `labels_sound`, a lineage form of the `LInv` conclusion, and the optional lineage-to-blast-radius corollary.

- [ ] Add a test theorem or compile probe that fails before the new theorem is present.
- [ ] Define the lineage projection used by the proof and show the initial state satisfies the existing analysis invariant.
- [ ] Use the one-step bridge to transfer `step_labels` through `runL` for all `n`.
- [ ] State `labels_sound_lineage` explicitly enough that each mask bit is witnessed by an origin in the slot's `d` lineage.
- [ ] Attempt the lineage-subset-blast-radius corollary; if it cannot be derived without an unstated relation, mark it `NOT ESTABLISHED` in code comments and receipt without weakening the theorem.
- [ ] Run `#print axioms` for every new theorem and for `labels_sound`; reject any `sorry` or new axiom and require exactly `[propext, Classical.choice, Quot.sound]`.

### Task 4: Instrument, run Slurm, and produce the receipt

**Files:**
- Create: `formal/Sporos/LineageInstrument.lean`
- Modify: `claude/research/2026-12-07-n21-lineage.sbatch`
- Create: `claude/research/2026-12-07-n21-lineage-receipt.md`

**Interfaces:**
- Consumes: `Lineage.lean`, `Asm1Examples` real Progs, the frozen v2 `measurements.details.tsv`.
- Produces: per-slot lineage intersections, analyzer-mask comparisons, v2 slot comparison, Slurm resource receipt, and SHA-256 manifest copied to `/var/lib/cephfs-slurm/training/claude/n21-lineage/`.

- [ ] Implement `#eval` traces over sensor `{0,9,10}`, parameters `{0,1,2}`, and getb streams `{0}`, `{1}`, `{2}`; retain W10 `CHECKPROG = false` as uncovered.
- [ ] Add the v2 slot-by-slot comparator and classify missing, extra, or differing keys rather than silently dropping them.
- [ ] Replace the sbatch placeholder with the pushed source commit and complete the self-contained fetch/checkout/HEAD check, node-local build, output copy, resource accounting, and hash collection.
- [ ] Run `sbatch --test-only` first, then submit only via `cat job.sbatch /etc/ssl/certs/ca-certificates.crt | sbatch -`.
- [ ] Read back the Slurm output, `sacct` wall time/MaxRSS, all theorem axiom lines, all 159 comparison keys, and every artifact hash.
- [ ] Write and copy the receipt, then verify its final SHA-256 and the final commit.

