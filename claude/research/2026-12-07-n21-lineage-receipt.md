# N-21 lineage receipt

Status: BLOCKED on the requested unconditional all-`n` simulation. The
lineage definitions and a clean Slurm build are OBSERVED; the requested
`labels_sound_lineage` theorem, instrumentation, and lineage-to-blast-radius
corollary are NOT ESTABLISHED.

## Base and scope

- Base HEAD recorded before work: `b8bd197195ef1b4ad55efa279b966b7aa41ee09d`.
- `Core.lean`, `Step.lean`, `Labels.lean`, and `LabelsSound.lean` had zero diff
  from that base. They remain untouched.
- Verified source commit fetched by the successful build: `1399e4add3f96e43a0a2c93fa919621e9b65936d`.
- Artifact-only job/receipt commits were made after that source build; no
  source semantics outside the new `Lineage*` files was changed.

## Added artifacts

- `formal/Sporos/Lineage.lean`: 415 lines. Defines `ValL`, `FrameL`, `StL`,
  `PRL`, `ResL`, `eraseVal`, `eraseFrame`, `eraseState`, `execPrimL`,
  `stepL`, and `runL`.
- `formal/Sporos/LineageTest.lean`: a kernel-decided counterexample showing
  why the requested simulation is false for arbitrary `Phys`.
- `formal/Sporos/LineageAxioms.lean`: `#print axioms` audit for the theorems
  that are actually present and for the unchanged `labels_sound`.
- `claude/research/2026-12-07-n21-lineage-prediction.md`: frozen before the
  first build; not edited afterward.
- `claude/research/2026-12-07-n21-lineage.sbatch`: self-contained Slurm job.

## Statements

The implemented lineage value is:

```lean
structure ValL where
  w : Nat
  d : Prov
```

The executable parallel semantics is:

```lean
def stepL (pr : Prog) (ph : Phys) (s : StL) : ResL := ...
def runL (pr : Prog) (ph : Phys) : Nat → StL → ResL
```

The proved erasure facts are observational helpers and initialization:

```lean
@[simp] theorem observe_eraseState (s : StL) :
  observeL s = observe (eraseState s)

theorem stateRel_eraseState (s : StL) :
  stateRel s (eraseState s)

theorem Sporos.Labels.erase_initL (pr : Prog) (msize : Nat) (inp : List Nat) :
  eraseState (initL pr msize inp) = init pr msize inp
```

The requested theorem is deliberately not stated:

```text
labels_sound_lineage: NOT ESTABLISHED
```

The reason is constructive, not a missing tactic. `Step` appends the taken
branch condition and branch origin to `St.pc`; `Lineage` deliberately omits
`St.pc`; and `provget`, `confget`, and `demand` inspect provenance. In the
decidable test program `[lit 0, jz 4, lit 99, jmp 5, lit 7, provget, exit]`,
after four steps:

```text
topWordL (runL ...) = some 1
topWord  (run  ...) = some 3
```

Therefore the requested all-`n` agreement on words, stacks, frames, control,
memory, output, and errors is false for arbitrary `Phys`; no false theorem,
`sorry`, or new axiom was committed. The lineage-subset-of-blast-radius
corollary is also NOT ESTABLISHED.

## Axiom audit

Observed from the successful `LineageAxioms.lean` build:

```text
Sporos.observe_eraseState       [propext, Quot.sound]
Sporos.stateRel_eraseState      [propext, Quot.sound]
Sporos.Labels.erase_initL        [propext, Quot.sound]
Sporos.Labels.labels_sound       [propext, Classical.choice, Quot.sound]
Sporos.tagL_word                no axioms
Sporos.epistemicCounterexample_lineage [propext]
Sporos.epistemicCounterexample_step    [propext]
```

`COMPILE_PASS` was observed, exit code was `0`, and a search found no `sorry`
or new `axiom` in the added files. The frozen P2 prediction nevertheless
FAILED because it required the exact three-axiom set for every new theorem;
the unchanged `labels_sound` itself has the exact expected set.

## Slurm receipt

- Successful job: `35932`.
- Node: `gpuorangefs-multi-r740-proxmox`.
- Partition: `cpu-hpc`.
- QOS: `normal`.
- Elapsed: `00:03:34` (batch); step `35932.0`: `00:03:12`.
- MaxRSS: `4042664K` for the compile step; batch MaxRSS `1183440K`.
- Source checkout: `HEAD=1399e4add3f96e43a0a2c93fa919621e9b65936d`, matching the
  expected commit.
- Earlier audit jobs `35914`, `35916`, `35918`, `35920`, `35922`, `35924`,
  `35926`, `35928`, and `35930` failed during proof repair or wrapper repair;
  they were not treated as successful evidence. Job `35932` is the only
  successful build receipt.

## Frozen predictions

- **P1 FAILED.** The predicted transfer proof was not completed; the
  unconditional simulation is refuted by the epistemic counterexample.
- **P2 FAILED.** `labels_sound` has the expected axioms, but the new named
  counterexample theorems do not have exactly that set.
- **P3 FAILED.** No Asm1Examples lineage instrumentation was run, so neither
  100% completeness nor equality to the v2 truth was established.
- **P4 FAILED.** W10 `CHECKPROG = false` was not re-evaluated in a lineage
  run, and there is no `labels_sound_lineage` coverage theorem.
- **P5 FAILED.** The new Lineage file is 415 lines, not the estimated ~850;
  the successful Slurm wall time was 3m34s, not the estimated ~15m.

These are classified failed predictions/anomalies, not deferred bug reports.

## Instrumentation and v2 comparison

The requested `#eval` sweep over W1, W4, W5, W7, W10, EMPTYISH, and UNSIGNED
was not run because its proof bridge depends on the false all-`n` simulation.
Consequently completeness and slot-by-slot lineage-v2 agreement are
NOT ESTABLISHED for every program:

| Program | v2 detail rows | lineage run | completeness | slot comparison |
|---|---:|---|---|---|
| W1 | 26 | not run | NOT ESTABLISHED | NOT ESTABLISHED |
| W4 | 37 | not run | NOT ESTABLISHED | NOT ESTABLISHED |
| W5 | 26 | not run | NOT ESTABLISHED | NOT ESTABLISHED |
| W7 | 51 | not run | NOT ESTABLISHED | NOT ESTABLISHED |
| W10 | 20 | not run | NOT ESTABLISHED | NOT ESTABLISHED |
| EMPTYISH | 13 | not run | NOT ESTABLISHED | NOT ESTABLISHED |
| UNSIGNED | 9 | not run | NOT ESTABLISHED | NOT ESTABLISHED |
| **total** | **182** | — | — | — |

The immutable v2 file therefore contains 182 data rows, while the frozen
prediction referred to 159 keys. That count mismatch is recorded as an
anomaly; this branch does not silently reinterpret it. The prior v2 artifact
also records the known W7 M miss at word 0, pc 10 (`analyzer=8`,
`intersection=9`), but that is not a measurement from this lineage branch.

## NOT ESTABLISHED

- all-`n` `runL`/`run` simulation for arbitrary `Phys`;
- `labels_sound_lineage` under the requested hypotheses;
- lineage subset of `Val.p` / blast radius;
- the seven-program `#eval` sweep and completeness values;
- all requested slot-by-slot comparisons and equality on 159 keys;
- any claim that the old `labels_sound` theorem has been replaced or
  strengthened.

## SHA-256

```text
8b7c87fd8b530fcb535d4a09534cbce432ac1c9b0265ae1006b9fe4719389b1a  formal/Sporos/Lineage.lean
a31891852e8a994af381a97cb9497669b4ccf137bbcceffd93d8e342ef3b28ad  formal/Sporos/LineageTest.lean
a815443a13f29a5c2299cb9d41404546c8fa4c144f95432bcd7f1ac761892372  formal/Sporos/LineageAxioms.lean
da44c21f23a036db6976ffa98b5e79afab8b6305654c42f0fca3e8e885c3d37e  claude/research/2026-12-07-n21-lineage-prediction.md
1fb496a8dcfe36cd824f888ef012f057ebe24a755d8d0606ef8d08f0b053c335  claude/research/2026-12-07-n21-lineage.sbatch
4b8c740d6488b1e0559ba4bd9908f1d0689c981d725da5389228456552058601  job-35932/lean-build.log
85df89b07ca32c1bcd3b40a8c43e389da9adaf5ab4038d893dec29143c4424f0  job-35932/status.txt
9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa  job-35932/exit-code
44b57a3555afa656c342d60edce1749698c22c28cb5eb456bdbc40128f624278  job-35932/allocation.txt
bd9d1b61de17f0ca5fa3cf71bc39a57d2f3cddb1ffe9265e292176454fd75c74  job-35932/revisions.txt
b93a7223a0106653f3451ad68c9d177188d1cc301f864b4bdde0c322d5618966  job-35932/inputs/2026-12-07-n21-lineage.sbatch
da44c21f23a036db6976ffa98b5e79afab8b6305654c42f0fca3e8e885c3d37e  job-35932/inputs/prediction-from-commit.md
658232f8390e3cfdfbf7a68d429c587f79f5e1e4ca8f17ff497a970add953f6a  v2/job-35776/measurements.details.tsv
```

The receipt's own hash is emitted after the final file write and recorded in
`/var/lib/cephfs-slurm/training/claude/n21-lineage/receipt.sha256`.

