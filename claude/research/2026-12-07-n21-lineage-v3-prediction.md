# N-21 v3 — data lineage as a shadow state: frozen predictions

Frozen 2026-12-07, before any build of v3 code. Branch `feat/n21-shadow-v3` from
`main` @ 5a113f018. Not edited after the first Slurm submission.

## Construction (as briefed, plus one implementation choice)

`StL := St × Shadow`; `stepL pr ph (s, sh) := (step pr ph s, dStep pr ph s sh)` on
`next`; `halt` carries the out-shadow, `fail` carries none. `Core`, `Step`,
`Labels`, `LabelsSound` untouched. The shadow is indexed by the addresses `step`
reads: `mem : Nat → Prov`, `tabs : Nat → Nat → Prov` (table, key; last write
wins through `tfind`), `ds`/`aux : List Prov`, `locs : List (List Prov)` (one
per frame), `out : List Prov`.

Implementation choice (declared here, before building): `dStep` is NOT a second
interpreter. It runs the unchanged `Sporos.step` on the *view* of `(s, sh)`:
`s` with every value's provenance replaced by its shadow and `pc := []`, under
a Phys whose `conf` cannot refuse a `demand` the real run accepted. The shadow
of the result is read back from that step. So `d(result) = d(operands) ++ [o]`
holds because `step` builds `q = ops ++ pc ++ [o]` with `pc = []`; the
instruction's own origin `[o]` is kept; `s.pc` never enters. The real words of
the next state come only from `step pr ph s` (so v1's `provget` counterexample
cannot change words), and the view is re-projected from the real state every
step (so v2's divergence of words inside the shadow cannot accumulate).

## Predictions

- P1 (simulation): `stepL_erase` and `runL_erase` (`Prod.fst`-style erasure of
  `stepL`/`runL` equals `step`/`run`) close by `rfl`/`cases`/induction on `n`,
  for arbitrary `Phys`. Confidence high.
- P2 (smoke test): the `tfind`/`tput` vs table-shadow lemma closes in under 40
  lines. Confidence high.
- P3 (hardest step): the alignment of `step` on the real state with `step` on
  the view (same outcome constructor, same frame skeleton, same stack lengths)
  — the case analysis over `execPrim`'s ~50 primitives. Expected 250–450 lines.
  This is the step most likely to remain open at the 2 h time box.
- P4 (labels): labels_sound for `d` follows from the existing `step_labels`
  applied to the view, given P3 and a lemma that `LInv` depends only on
  provenances and lengths; `labels_sound_gen` is parametric over a one-step
  "skeleton simulation into `step`" discipline, and the `p` instance (view =
  identity) reproduces `labels_sound` verbatim in under 30 lines.
- P5 (axioms): every new theorem prints at most
  `[propext, Classical.choice, Quot.sound]`; no `sorry`, no new axiom.
- P6 (size/time): about 700 new Lean lines in total if all of steps 1–6 close;
  each Slurm build under 15 minutes wall time; 0 local builds.
- P7 (outcome): probability of DONE through step 6 within 2 h: about 25%. Most
  likely outcome: steps 1, 4 (construction, simulation, table lemma, shape) and
  the generic theorem with its `p` instance closed; P3 and so step 5/6 open,
  receipt ends BLOCKED.
- P8 (instrumentation, step 7): not reached in the time box.
