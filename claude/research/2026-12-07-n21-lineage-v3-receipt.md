# N-21 v3 receipt: data lineage as a shadow state, `labels_sound` generalised

Date: 2026-12-07. Branch `feat/n21-shadow-v3` (from `main`). No PR, no issue.
Predictions frozen in `claude/research/2026-12-07-n21-lineage-v3-prediction.md`,
commit `ddadb8679`, before any build (sha256 `a854e345…d63f`, re-verified inside
job 36141's checkout).

## Construction (as fixed by the brief)

* `StL := St × Shadow`; `stepL pr ph (s, sh)` = `(step pr ph s, dStep pr ph s sh)` on
  `ok`, error carries no shadow (`Shadow.lean`: `Shadow`, `dStep`, `stepL`, `runL`).
* Shadow fields exactly `mem : Nat → Prov`, `tabs : Nat → Nat → Prov`, `ds aux : List Prov`,
  `locs : List (List Prov)`, `out : List Prov`.
* Core/Step/Labels/LabelsSound/Val/`v.p`/Dag*/conf untouched (`git diff main -- formal/Sporos/{Core,Step,Labels,LabelsSound}.lean` is empty).
* Implementation choice (declared in P3 before building): `dStep` runs the **unchanged**
  `step` on `view s sh` — `s` with every provenance replaced by its shadow slot and
  `pc := []` — under `physD ph s` (`conf := fun _ => wsum s.ds`, so `demand` cannot fail
  on the view), and reads the shadow back with `shadowOf`. Hence `d(result) =
  d(operands) ++ [o]` by construction, never `s.pc`. Real words come only from
  `step pr ph s`; the view is re-projected from the real state each step. The v2 `ValL`
  construction is not reused.

## Results per step

| # | Step | Status | Theorems (file) |
|---|------|--------|-----------------|
| 1 | Discipline extraction | DONE | header D1–D7 with LabelsSound.lean line refs; `frameKey`, `pskel` (`LabelsSoundGen.lean`) |
| 2 | `labels_sound_gen` | DONE | `SL_congr`, `below_map`, `chainL_skel`, `linv_skel`, `frameOK_skel`, `chain_skel`, `inv_skel`, `Iter`, `labels_sound_gen` (`LabelsSoundGen.lean`) |
| 3 | `p` instance (regression) | DONE | `run_iter`, `labels_sound_viaGen`, plus an `example` that `labels_sound` has the identical type (`LabelsSoundGen.lean`) |
| 4 | Shadow + dStep; `tfind`/`tput` lemma, then shape lemma | DONE | `stepL_erase`, `runL_erase`, `tfind_view`, `tabShadow_tput`, `tabShadow_tput_other`, `tabShadow_tnew`, `shape_shadowOf` (`Shadow.lean`); `execPrim_view`, `view_step`, `shape_stepL`, `dStep_eq` (`ShadowAlign.lean`) |
| 5 | `d` instance | DONE | `disc_lineage`, `labels_sound_lineage` (`Shape s sh ∧ LInv sigs pr (view s sh)` along every `runL`), `measured_sound_lineage` (`ShadowLabels.lean`) |
| 6 | Corollary d ⊆ p per slot, every step | OPEN (moved to `formal/n21wip/`, out of every lean_lib glob) | `execPrim_sub`, `step_sub`, `dsub_stepL`, `lineage_sub_provenance`, `lineage_sub_provenance_ds` (`ShadowSub.lean`) |
| 7 | `#eval` vs v2 truth (182 rows) | NOT STARTED | — |

## Axioms (`#print axioms`, Slurm logs)

All ⊆ `[propext, Classical.choice, Quot.sound]`; no `sorry`, no new axiom.
Confirmation job 36158 at `998bca739` (`lean-*.log`; 25 theorems, `grep sorry` over all logs: no hits):

```
'Sporos.Labels.linv_skel' depends on axioms: [propext]
'Sporos.Labels.inv_skel' depends on axioms: [propext]
'Sporos.Labels.labels_sound_gen' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Labels.run_iter' depends on axioms: [propext]
'Sporos.Labels.labels_sound_viaGen' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.stepL_erase' depends on axioms: [propext]
'Sporos.Shadow.runL_erase' depends on axioms: [propext]
'Sporos.Shadow.stepL_next' depends on axioms: [propext]
'Sporos.Shadow.tfind_view' depends on axioms: [propext]
'Sporos.Shadow.tabShadow_tput' depends on axioms: [propext]
'Sporos.Shadow.tabShadow_tput_other' depends on axioms: [propext]
'Sporos.Shadow.tabShadow_tnew' depends on axioms: [propext, Quot.sound]
'Sporos.Shadow.shape_shadowOf' depends on axioms: [propext, Quot.sound]
'Sporos.Shadow.zipP_map' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.viewFrames_key' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.execPrim_view' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.view_step' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.shape_stepL' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.dStep_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.viewFrames_frameKey' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.pskel_view_shadowOf' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.runL_iter' depends on axioms: [propext]
'Sporos.Shadow.disc_lineage' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.labels_sound_lineage' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.measured_sound_lineage' depends on axioms: [propext, Classical.choice, Quot.sound]
```

## Slurm builds (cpu-hpc, QOS normal, excluded nodes as briefed; Lean v4.33.0 from /orangefs/training/claude/n01-lean-4.33.0/)

Every job fetches the commit under test by git and checks HEAD; results are Slurm step names `r-<Module>-<PASS|FAIL>`, read with `sacct`.

| Job | Commit | Node | Wall | Result (sacct step names) |
|-----|--------|------|------|---------------------------|
| 36131 | a47450f0e | dl380-dl380-proxmox | 2:10 | 10 modules `r-*-PASS` through LabelsSoundGen + Shadow; ShadowAlign/ShadowLabels not yet written (ABSENT) |
| 36140 | 1b873287d | gpuorangefs-multi-r740-proxmox | 1:38 | `r-ShadowAlign-FAIL` (store cases, unreduced `match`) |
| 36141 | 9aebd5143 | gpuorangefs-multi-r740-proxmox | 1:09 | all 12 modules `r-*-PASS` (steps 1–5 green) |
| 36144 | 6fb83bc27 | gpuorangefs-multi-r740-proxmox | 1:30 | `r-ShadowSub-FAIL` (helper lemmas + 14 residual goals) |
| 36146 | 373876597 | gpuorangefs-multi-r740-proxmox | 2:24 | `r-ShadowSub-FAIL` (store/copy/fill/alloc goals; heartbeats) |
| 36148 | e46bc3a52 | gpuorangefs-multi-r740-proxmox | 1:48 | `r-ShadowSub-FAIL` (`split_ifs` absent without Mathlib; `step_sub` arms) |
| 36149 | edc50fb0b | gpuorangefs-multi-r740-proxmox | 1:49 | `r-ShadowSub-FAIL` (`step_sub` and the rest elaborate; 14 goals left in `execPrim_sub`) |
| 36151 | 3f69abbf4 | gpuorangefs-multi-r740-proxmox | 29:24 | `r-ShadowSub-FAIL` (`execPrim_sub` hit the 4M-heartbeat limit) |
| 36158 | 998bca739 | gpuorangefs-multi-r740-proxmox | 1:09 | all 12 library modules `r-*-PASS`; ShadowSub out of the glob and out of the build list |

Slurm builds: 9. Every job checks HEAD against the expected commit inside the sbatch (job 36158: `HEAD=998bca73… expected=998bca73…`). Logs are in `/orangefs/training/claude/n21-lineage/job-<ID>/`.

Local builds: **0**. (Local elan toolchain was used only to grep Lean core sources for lemma names.)

## Skills

* superpowers:brainstorming: invoked. The design gate was satisfied by the founder brief, which fixed the construction.
* superpowers:verification-before-completion: invoked before writing this receipt. Every claim here is backed by a Slurm log or sacct step name.
* superpowers:test-driven-development: not formally invoked. The proof analogue (frozen predictions, then build, then compare) was used instead.
* /workflow: not used, because the Workflow tool needs an explicit multi-agent opt-in in-session.
* /ultracode: **not an installed skill** in this environment.
* /deep-research: used for the short prior-art pass (one research subagent).

## Prior art (3 closest)

1. J. Cheney, A. Ahmed, U. A. Acar, "Provenance as Dependency Analysis", MSCS 21(6), 2011 (arXiv:0708.2173). Dependency provenance with an erasure lemma (Lemma 4.3) and an annotated type system as a sound upper bound. Pen-and-paper. Closest to the d ⊆ p corollary (dynamic dependency ⊆ static/label over-approximation).
2. A. Azevedo de Amorim et al., "A Verified Information-Flow Architecture", POPL 2014 (DOI 10.1145/2535838.2535839). Coq refinement between tagged abstract/concrete machines. Mechanised, but has no separate shadow lineage and no static label analysis.
3. D. Ly, N. Kosmatov, F. Signoles, F. Loulergue, "Soundness of a Dataflow Analysis for Memory Monitoring", HILT 2017. Shadow memory plus a static dataflow analysis, with a mostly paper soundness argument.

Delta here: the shadow is a separate state component driven by the *unchanged* VM step on a re-projected view, and the label theorem is proved once, generically over a skeleton discipline, then instantiated for both `p` and `d`. All of it is mechanised in Lean 4.

## Predictions graded

| # | Prediction | Outcome | Grade |
|---|------------|---------|-------|
| P1 | erasure by rfl/cases/induction | `stepL_erase`, `runL_erase` closed this way | TRUE |
| P2 | table lemma under 40 lines | `tfind_view` … `tabShadow_tput_other`: 27 lines | TRUE |
| P3 | alignment 250–450 lines, most likely left open | `ShadowAlign.lean` is 363 lines and **closed** | size TRUE, "open" FALSE |
| P4 | `d` labels via the view + "LInv depends only on skeleton"; `p` instance under 30 lines | `linv_skel` + `disc_lineage` + `labels_sound_lineage`; `p` instance 28 lines | TRUE |
| P5 | axioms ⊆ [propext, Classical.choice, Quot.sound], no sorry | holds for all 25 built theorems | TRUE |
| P6 | ~700 lines; each build under 15 min; 0 local builds | 1574 lines (1236 built and green, 338+ open WIP); job 36151 took 29 min; 0 local builds | FALSE / FALSE / TRUE |
| P7 | DONE ≈25%, most likely BLOCKED at P3 | BLOCKED, but at step 6 (P3 and step 5 closed) | outcome TRUE, location FALSE |
| P8 | step 7 not reached | not reached | TRUE |

## Open goals

All open goals are in `formal/n21wip/ShadowSub.lean`, theorem `execPrim_sub` (line 248): the
d ⊆ p statement for a single primitive. The last run that reported each goal separately was
job 36149 (200k heartbeats). It left **14 residual goals** after the closing `simp_all`/`grind`.
The line given is the `execPrim` case in `Sporos/Step.lean`.

| # | Case | Goal (abridged) | Diagnosis |
|---|------|-----------------|-----------|
| 1–2 | `st8` (Step.lean:67) | mem slot `x ∈ qa ++ qb ++ [o']` on `a.w ≤ x < a.w+1` ⊆ real `a.p ++ b.p ++ pc ++ [o']`; and `mem ∧ TabSub ∧ SubOut` after `St.st` | the `Option.some s' = some s2` from `St.st` is never inverted, so `s2`/`pm` stay abstract |
| 3–4 | `st16` (:68) | same, width 2 | same |
| 5–6 | `st32` (:69) | same, width 4 | same |
| 7–8 | `st64` (:70) | same, width 8 | same |
| 9 | `copy` | `x ∈ (s2'.mem x).p → x ∈ (if b.w ≤ x < b.w+a.w then … else s.mem x).p` | `s2'` from the view is not substituted, so the `if` needs a case split plus `hmem` on the source slot |
| 10 | `fill` | same shape, value `a.w % 256` | same |
| 11 | `mcmp` | result ⊆ `a.p ++ b.p ++ c.p ++ pc ++ o' :: foldr (mem (c.w+i)).p ++ (mem (b.w+i)).p` | the view's `res'` is not substituted; needs `mem_foldr_app2` plus `hmem` per index |
| 12 | `alloc` | `SubP res' [{wrap s.hp, a.p ++ pc ++ [o']}]` ∧ frame | `res'` is not substituted |
| 13 | `release` | `mem ∧ TabSub ∧ SubOut` with `h' : res' = [] ∧ {…} = s2'` | the conjunction in `h'` is not destructured before `subst` |
| 14 | `strhash` | result ⊆ `… ++ flatten (map (mem (b.w+i)).p (range a.w))` | `res'` is not substituted; needs a `flatten`/`map` membership lemma plus `hmem` |

Root cause shared by all 14: in the tactic chain, `obtain ⟨_, _⟩ := ‹_ ∧ _›` (ShadowSub.lean:270)
elaborates with metavariable conjuncts. It fails (`assumption` failed, 270:31) and never splits
`h'`, so `subst_vars` cannot remove `res'`/`s2'`. Round 5 raised `maxHeartbeats` to 4M to absorb
the brute force, and the 98-case `cases p <;> …` chain then hit the limit (246:0, job 36151, 29 min).

Downstream, also open: `step_sub` (313), `dsub_stepL` (521), `lineage_sub_provenance` (527),
`lineage_sub_provenance_ds` (548). They elaborate (job 36149 reported no error in them), but the
kernel rejects them with `unknown constant execPrim_sub`. They close as soon as `execPrim_sub` does.

Suggested fix: split `execPrim_sub` per primitive family into separate lemmas (stores; copy/fill;
mcmp/strhash; alloc/release; the rest by the current chain). Destructure `h'` with `cases h'`
using explicit `Option`/`PR` injection lemmas, not `‹_ ∧ _›`. Then each case is a direct
`hmem`/`hq` argument.

BLOCKED 998bca739 14 execPrim_sub residual cases (st8/16/32/64, copy, fill, mcmp, alloc, release, strhash): view-side `h'` equations never destructured, brute-force chain exceeds heartbeats
