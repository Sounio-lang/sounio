# N-21 step 6 (d ⊆ p): frozen predictions

Branch `feat/n21-dsub`, from the head of PR #3869 (`ba8656220`). Written and committed before
any build. Time box 2 h from 12:36Z (ends about 14:36Z).

## Starting state

`formal/n21wip/ShadowSub.lean` (outside every `lean_lib` glob). Job 36149 (`edc50fb0b`, default
200k heartbeats) left 14 goals in `execPrim_sub` after the brute-force chain. Re-reading that
log for this plan corrects the classification in the v3 receipt: goals 1, 3, 5 and 7 are
**`ld8/16/32/64`** (hypotheses `x : Option (Nat × Prov)`, `pm` from `St.ld`), and goals 2, 4, 6
and 8 are **`st8/16/32/64`** (hypotheses `Option St`). The receipt listed all eight as stores.
The remaining six are `copy`, `fill`, `mcmp`, `alloc`, `release` and `strhash`.

## Plan

* Split `execPrim_sub` into a dispatcher. `cases p`; the 14 primitives above each get a
  family lemma (loads, stores, copy, fill, mcmp, strhash, alloc, release). The rest keep
  the job-36149 brute-force chain (which closed them at 200k heartbeats) under `all_goals`.
* Each family lemma takes the real and view `execPrim` equations through an `rfl`
  characterisation into a small local definition (`ldK`, `stK`, …). It destructures the
  `Option`/`if`/`PR.ok` equations explicitly (no `simp_all`, no `‹_ ∧ _›`). It proves
  memory containment with three shared lemmas: `qOf_sub` (operand provenance, view ⊆ real),
  `foldr_psub` (byte-range provenance) and a by-cases on the written range.
* Then `step_sub` … `lineage_sub_provenance_ds` as already drafted. They elaborated in 36149,
  but the kernel lacked `execPrim_sub`. Move the file back into `formal/Sporos/` only if it
  builds; add its headline theorems to `Bootstrap/AxiomReport.lean`.

## Predictions

- Q1: the 14 cases close with explicit destructuring. The family lemmas plus shared helpers
  add 150–300 lines. Confidence medium.
- Q2: no case needs more than the default 200k heartbeats once `simp_all`/`grind` are out of
  the 14 cases. Every Slurm build finishes in under 5 min.
- Q3: the dominant failure mode is elaboration detail (inaccessible names after `split`,
  matcher defeq for the `rfl` characterisations), not mathematics. 3–6 Slurm builds to green.
- Q4: once `execPrim_sub` exists, `step_sub`, `dsub_stepL`, `lineage_sub_provenance` and
  `lineage_sub_provenance_ds` pass with no or minimal changes (at most 2 fix rounds).
- Q5: axioms of every new theorem ⊆ `[propext, Classical.choice, Quot.sound]`; no `sorry`.
- Q6: 0 local builds.
- Q7: DONE within the 2 h box: about 60%.
