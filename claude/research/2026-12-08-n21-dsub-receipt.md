# N-21 step 6 receipt: d ⊆ p for every slot at every step

Date: 2026-12-08. Branch `feat/n21-dsub`, from the head of PR #3869 (`ba8656220`). Since then
it has absorbed PR #3869's later commit `1b1cfdc91` (changelog fragment, submit helper) by merge.
Predictions were frozen in `claude/research/2026-12-08-n21-dsub-prediction.md` at `7e14354a5`,
before any build.
Time box: 12:36Z–14:36Z. Green at 12:46Z (first build); final verification 12:50Z.

## Result

`formal/Sporos/ShadowSub.lean` (moved back from `formal/n21wip/` once it built):

```lean
def DSub (s : St) (sh : Shadow) : Prop :=
  SubP sh.ds s.ds ∧ SubP sh.aux s.aux ∧ SubLocs sh.locs s.rs ∧ (∀ x, PSub (sh.mem x) (s.mem x).p) ∧
    TabSub s.tabs sh.tabs ∧ SubOut sh.out s.out

theorem lineage_sub_provenance (pr : Prog) (ph : Phys) (msize : Nat) (inp : List Nat) (n : Nat)
    (s : St) (sh : Shadow) (h : runL pr ph n (init pr msize inp) (shInit pr msize inp) = .next s sh) :
    Shape s sh ∧ DSub s sh
```

The lineage of every slot the machine has is contained in that slot's provenance. That
covers the data and auxiliary stacks, the locals of every frame, every memory byte, every
table entry `tfind` can return and every output byte, at every step of every run, for any
`Phys`.

Supporting theorems:
- `execPrim_sub` dispatches each primitive.
- Family lemmas: `fam_ld`, `fam_st`, `fam_copy`, `fam_fill`, `fam_mcmp`, `fam_strhash`, `fam_alloc` and `fam_release`.
- Shared helpers: `qOf_sub`, `foldr_sub`, `foldr_psub`, `sub_ld`, `sub_st` and `shape1`–`shape3`.
- Step and run: `step_sub`, `dsub_stepL` and `lineage_sub_provenance_ds`.

`Bootstrap/AxiomReport.lean` now imports `Sporos.ShadowSub` and prints the 5 headline
theorems. `scripts/ci/lean_axiom_report.sh --bootstrap` builds `Sporos.ShadowSub`.
`scripts/dev/gen_axiom_inventory.sh --check` reports the inventory up to date (sorry=0).

### How the 14 cases closed

Each family lemma does the same four things:
1. Rewrites both `execPrim` equations through an `rfl` characterisation (`ldK`, `stK`, `cpK`, `flK`, `mcK`, `shK`, `alK`, `rlK`). These are the primitive's own code, with the operand provenance named `qOf args pc o`.
2. Destructures the `Option`/`if`/`PR.ok` equations explicitly (`ldK_ok`, `stK_ok`, `split at h <;> try cases h`).
3. Proves operand provenance with `qOf_sub`, using the view's empty context label.
4. Proves byte-range provenance with `foldr_psub`, and the written range with a by-cases on the range condition.

The other primitives still go through the earlier case-split chain under `all_goals`, at the
default 200k heartbeats.

**Correction to the v3 receipt.** Its open-goal table called goals 1–8 "stores, two goals
each". In fact goals 1/3/5/7 were `ld8/16/32/64` and goals 2/4/6/8 were `st8/16/32/64`, as
recorded in the frozen prediction. The root cause it named (view-side equations never
destructured) was right.

## Axioms

Job 36177, `lean-AxiomReport.log`: 32 `Sporos.*` theorems, consisting of `labels_sound`, `measured_sound`, the 25 v3 theorems and the 5 above. No `sorryAx`.
- 10 depend on `[propext]`.
- 2 depend on `[propext, Quot.sound]`.
- 20 depend on `[propext, Classical.choice, Quot.sound]`.

```
'Sporos.Shadow.execPrim_sub' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.step_sub' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.dsub_stepL' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.lineage_sub_provenance' depends on axioms: [propext, Classical.choice, Quot.sound]
'Sporos.Shadow.lineage_sub_provenance_ds' depends on axioms: [propext, Classical.choice, Quot.sound]
```

## Slurm builds (cpu-hpc, QOS normal, excluded nodes as briefed; Lean v4.33.0 from /orangefs/training/claude/n01-lean-4.33.0/)

| Job | Commit | Node | Wall | Result (sacct step names) |
|-----|--------|------|------|---------------------------|
| 36175 | a9a16c74f | dl380-dl380-proxmox | ~1:10 | 12 modules `r-*-PASS`, `r-ShadowSub-PASS` (n21wip, 14 s), `r-AxiomReport-PASS` (27) |
| 36176 | f8edcef40 | dl380-dl380-proxmox | 1:09 | 13 modules incl. `Sporos/ShadowSub` `r-*-PASS`, `r-AxiomReport-PASS` (32) |
| 36177 | 87720f190 | dl380-dl380-proxmox | 1:09 | same as 36176 on the final head (after merging the PR branch) |

Every job checks HEAD against the expected commit inside the sbatch
(`claude/research/2026-12-08-n21-dsub.sbatch`, prediction in its header). Logs are in
`/orangefs/training/claude/n21-lineage/job-<ID>/`. PR #3869's merged head was verified the same
way in job 36174 (`ba8656220`).

Local builds: **0**.

## Predictions graded

| # | Prediction | Outcome | Grade |
|---|------------|---------|-------|
| Q1 | 14 cases close by explicit destructuring; family lemmas + helpers 150–300 lines | all 14 closed; that section is 310 lines | closes TRUE; size FALSE (by 10 lines) |
| Q2 | default heartbeats suffice; every build under 5 min | no `maxHeartbeats` option; builds 1:09–1:10 | TRUE |
| Q3 | failures are elaboration detail; 3–6 builds to green | the **first** build was green | FALSE (overestimated) |
| Q4 | `step_sub` … `lineage_sub_provenance_ds` pass with at most 2 fix rounds | 0 changes needed | TRUE |
| Q5 | axioms ⊆ [propext, Classical.choice, Quot.sound]; no sorry | as above | TRUE |
| Q6 | 0 local builds | 0 | TRUE |
| Q7 | DONE about 60% | DONE | TRUE |

## Other changes on this branch

* **Security (automated review finding, valid).** The Slurm submit helpers wrote the job script
  to a fixed name in the group-writable `n21-lineage/` directory, so a group member could plant
  a symlink there. `n21v3-submit.sh` and `n21dsub-submit.sh` now set `umask 077`, validate the
  commit as 40 hex digits, refuse a symlinked directory and write through `mktemp`. Jobs 36176
  and 36177 were submitted with the fixed helper. The same fix went onto PR #3869 (`1b1cfdc91`).
* **CI on PR #3869.** The Impact job failed because the PR had no changelog fragment
  (`scripts/ci/lean_axiom_report.sh` counts as a CI script). That run's Contracts and
  CI Decision failures followed from it (`CONTRACTS_SHARDS_FAIL core=skipped`). Added
  `changelog.d/n21-shadow-v3.added.md` there and `changelog.d/n21-dsub.added.md` here.
* **Lint warnings** (7, non-fatal), none fixed here:
  * unused pattern names in `subP_set` (103:9, 103:17);
  * unused `simp` arguments in the case-split chain carried over into `execPrim_sub` (592:25, 592:32, 597:25).

  None is in the new family lemmas.

## Skills

* superpowers:verification-before-completion applies. Every claim here cites a Slurm job, its
  HEAD check and a sacct step name.
* TDD was not formally invoked; frozen predictions served as the proof analogue.
* /workflow was not used (no in-session opt-in).

DONE 87720f190 Q1=closes-TRUE/size-FALSE Q2=TRUE Q3=FALSE Q4=TRUE Q5=TRUE Q6=TRUE Q7=TRUE
