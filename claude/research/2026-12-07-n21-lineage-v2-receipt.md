# N-21 lineage semantics v2 receipt — BLOCKED

Status: BLOCKED at the coordinator's stop request. No proof repair or new
build was started after that request. The last local Lean check was terminated
when it was still running.

## Commits and scope

- Base recorded for this lane: `b8bd197195ef1b4ad55efa279b966b7aa41ee09d`.
- Implementation WIP commit: `326c23c1e969cf870ab520b431a6e8d4ddadb2d5`.
- The receipt is a subsequent metadata commit; the implementation commit above
  is the final checked source snapshot described by this receipt.
- Branch: `feat/n21-lineage-semantics`.
- Protected files `formal/Sporos/{Core,Step,Labels,LabelsSound}.lean` remain
  unchanged, as do `Val`, `Dag*`, and `Phys.conf`.
- Files present for the lane: `formal/Sporos/Lineage.lean`,
  `formal/Sporos/LineageTest.lean`, `formal/Sporos/LineageEval.lean`,
  `formal/Sporos/LineageAxioms.lean`, and the frozen prediction file.
- The existing `Sporos.Main` and other pre-existing library roots do not import
  `Sporos.Lineage`. Only the new auxiliary Lineage test/evaluation/axiom files
  import it. Thus the broken new module is not imported by main/CI roots.

## Implemented definitions and attempted theorem statements

The source contains the v2 construction: `ValL` has `w`, ordinary `p`, and
data-only `d`; `StL` retains `pc`; `stepL` retains the Step computation of
`w` and `p`; and `eraseState` drops only `d`.

The exact theorem statements attempted were:

```lean
theorem eraseState_setTop (s : StL) (f : FrameL) :
    eraseState (s.setTop f) = (eraseState s).setTop (eraseFrame f)

theorem execPrimL_erase {ph : Phys} {p : Prim} {args : List ValL} {s : StL} {o : Origin} :
    erasePRL (execPrimL ph p args s o) =
      execPrim ph p (args.map eraseVal) (eraseState s) o

theorem primStepL_erase (ph : Phys) (p : Prim) (f : FrameL) (s : StL) (o : Origin) :
    eraseResL (primStepL ph p f s o) =
      primStep ph p (eraseFrame f) (eraseState s) o

theorem stepL_erase (pr : Prog) (ph : Phys) (s : StL) :
    eraseResL (stepL pr ph s) = step pr ph (eraseState s)

theorem runL_erase (pr : Prog) (ph : Phys) (n : Nat) (s : StL) :
    eraseResL (runL pr ph n s) = run pr ph n (eraseState s)

theorem execPrimL_sub {ph : Phys} {p : Prim} {args : List ValL} {s : StL} {o : Origin}
    (hs : StateSub s) (ha : ∀ v ∈ args, ValSub v) :
    PRLSub (execPrimL ph p args s o)

theorem stepL_sub {pr : Prog} {ph : Phys} {s t : StL} (hs : StateSub s)
    (h : stepL pr ph s = .next t) : StateSub t

theorem runL_sub (pr : Prog) (ph : Phys) :
    ∀ (n : Nat) (s : StL), StateSub s →
      match runL pr ph n s with
      | .next t => StateSub t
      | _ => True

theorem lineage_sub_blast (pr : Prog) (ph : Phys) (msize : Nat) (inp : List Nat)
    (n : Nat) (s : StL)
    (h : runL pr ph n (initL pr msize inp) = .next s) :
    StateSub s
```

`labels_sound_lineage` was not declared: the stop occurred before the required
transfer from `labels_sound` to `d` could be proved. There is therefore no
weakened substitute theorem.

## Open goals from the last completed local check

The final explicit check before the stop was `/tmp/n21-lineage-explicit1.log`.
The later explicit check was launched but terminated and produced no completed
diagnostic. The following are the still-open goals recorded by the completed
check (goal text is trimmed, but preserves the discriminating expression).

| File:line | Trimmed goal or error | Diagnosis |
|---|---|---|
| `formal/Sporos/Lineage.lean:683` | `primStepL_erase ph p f s1 o` has an equality whose erased result still differs structurally from the `step` primitive branch | Missing normalization of the erased `PR`/state record map after the primitive result; the theorem itself was not refuted. |
| `:1535` | `StateSub ({ds := ?ds', ...}.setTop ?f')` does not unify with the literal-push state | `s1` and `setTop` were not reduced by `apply`; needs an explicit constructed state followed by `simpa`. |
| `:1548` | Same `stateSub_ds_setTop` unification failure for the two `str` values | Same missing record normalization, not a semantic counterexample. |
| `:1563` | Same `stateSub_ds_setTop` unification failure for `tagL ... v :: s.ds` | Same helper application shape mismatch. |
| `:1572` | `StateSub t` remains in the `s1.ds = []`/`tor` branch | The case split was on the step-adjusted state rather than the source stack, so the dependent match did not reduce. |
| `:1575` | Cannot eliminate `ResL.next t = match s.ds with ...` | Dependent elimination failed because the source match was not reduced before `cases h`. |
| `:1586` | `StateSub t` remains in the empty `fromr` branch | Same wrong-state case split for the auxiliary stack. |
| `:1589` | Cannot eliminate `ResL.next t = match s.aux with ...` | Dependent match not reduced before equality elimination. |
| `:1600` | `StateSub t` remains in the empty `rfetch` branch | Same wrong-state case split for the auxiliary stack. |
| `:1603` | Cannot eliminate `ResL.next t = match s.aux with ...` | Dependent match not reduced before equality elimination. |
| `:1618` | `stateSub_ds_setTop hs1` does not unify for `locget` | Same explicit-state/setTop normalization issue. |
| `:1627` | `StateSub t` remains in the empty `locset` branch | The source data stack match was not reduced in the dependent result. |
| `:1631` | Cannot eliminate the successful `locset` result match | Dependent equality elimination was attempted before reducing the match. |
| `:1637` | `StateSub t` remains in the false local-index branch | The failure branch was not discharged by the simplified hypothesis in that proof version. |
| `:1641` | `stateSub_setTop hs1 f hloc` has `pc := f.pc`, expected `pc := t'` | The jump frame was not instantiated with the target program counter. |
| `:1644` | `StateSub t` remains in the empty `jz` branch | The `jz` source stack match was not reduced before using the result equality. |
| `:1648`, `:1651` | Cannot eliminate successful `jz` result with conditional target pc | Dependent match plus conditional branch was not normalized before `cases h`. |
| `:1655` | `StateSub t` remains in the empty `jnz` branch | Same source-stack match issue as `jz`. |
| `:1659`, `:1662` | Cannot eliminate successful `jnz` result with conditional target pc | Same dependent-match normalization issue as `jz`. |
| `:1677` | `simp` made no progress while proving the new call-local value is `ValSub` | The `List.replicate` membership shape needs a dedicated lemma or an explicit `valSub_raw` proof. |

These diagnostics are proof-engineering failures in the unfinished theorem;
none establishes a semantic counterexample to the v2 construction. The
counterexample regression source is present in `LineageTest.lean`, but it was
not recompiled after the stop.

## What built and axiom evidence

No successful `Sporos.Lineage` module build or `.olean` was produced for the
committed source. The local checks elaborated declarations before the first
failure, including the ordinary-erasure helper region and the primitive
erasure theorem, but this is not a successful module build.

Consequently there is no valid `#print axioms` output for a new theorem in
this receipt. `LineageAxioms.lean` is stale with respect to the unfinished
source and was not used to manufacture an axiom claim. No `sorry` or new
`axiom` occurs in the committed `Lineage.lean`; that fact does not turn the
unbuilt theorem into a proof.

The unchanged theorem was not axiom-printed in this stopped turn. The required
labels theorem remains exactly:

```lean
theorem labels_sound (pr : Prog) (ph : Phys) (sigs : List Sig)
    (hp : checkProg pr = true) (hl : labelsOk sigs pr = true)
    (msize : Nat) (inp : List Nat) (n : Nat) (s : St)
    (h : run pr ph n (init pr msize inp) = .next s) : LInv sigs pr s
```

The requested `labels_sound_lineage` remains NOT ESTABLISHED. The exact
transfer boundary is `formal/Sporos/LabelsSound.lean:38-40`, where `Sound`
quantifies origins in `v.p`; the one-step proof is at `:558-560`; and the
published theorem is at `:972-975`. The v2 ordinary simulation preserves `p`,
but no proof that the labels invariant transfers to the separate data-only
`d` was completed.

## Builds and instrumentation

- Local Lean invocations recorded in `/tmp/n21-lineage-*.log`: 92 total
  records; the final `explicit2` invocation was terminated at the stop, so it
  was not counted as a completed build. The completed logs are local checks,
  not the required Slurm full build.
- New v2 Slurm builds after the follow-up correction: 0.
- Earlier lane Slurm attempts visible in the lane output directory (jobs
  `35996, 36000, 36002, 36008, 36012, 36014, 36016, 36018`) were failed or
  canceled attempts and yielded no successful proof/evaluation receipt. No
  other lane was touched.
- The required Asm1 sweep was not run to a verified result. The comparison
  artifact exists with 182 data rows; the prior frozen key count is 159. The
  23-row difference is therefore recorded as an anomaly, not silently
  collapsed: the extra rows are synthetic word-2 slots (W1 4, W4 4, W5 4,
  W7 4, EMPTYISH 3, UNSIGNED 4; W10 0).

| Program | Lineage completeness | Slot-by-slot comparison with v2 truth |
|---|---|---|
| W1 | NOT RUN | NOT RUN; 26 truth rows available |
| W4 | NOT RUN | NOT RUN; 37 truth rows available |
| W5 | NOT RUN | NOT RUN; 26 truth rows available |
| W7 | NOT RUN | NOT RUN; 51 truth rows available |
| W10 | NOT RUN; theorem coverage also NOT ESTABLISHED | NOT RUN; 20 truth rows available |
| EMPTYISH | NOT RUN | NOT RUN; 13 truth rows available |
| UNSIGNED | NOT RUN | NOT RUN; 9 truth rows available |

The known limit is WRITE: data-only lineage is a sound lower bound when proved,
but it is imprecise for selection by a measured value; for example,
`table[index(sensor)]` can have lineage `{literal}`. This is a precision limit,
not a soundness defect.

## Frozen predictions

Prediction file: `claude/research/2026-12-07-n21-lineage-v2-prediction.md`,
unchanged and frozen before v2 code checking.

- P1: NOT ESTABLISHED; `stepL_erase`/`runL_erase` were not accepted as a
  successful module theorem.
- P2: NOT DECIDABLE from this stopped state; no new-theorem `#print axioms`
  output was produced.
- P3: NOT DECIDABLE; the sweep and 182-row slot comparison were not run to a
  verified result.
- P4: NOT DECIDABLE in this stopped state; no fresh W10 instrumentation was
  run.
- P5: FAILED for the line-count component: the WIP adds 1,058 lines to
  `Lineage.lean` over the implementation base, versus the frozen estimate of
  about 900. Slurm wall time is NOT ESTABLISHED because no successful v2
  Slurm build ran.

## Artifact hashes

Hashes below are for the implementation snapshot before adding this receipt:

```text
019bf1d486ca231ac85f7a70858a813a0762f98baf7b16d484aed141378d6e69  formal/Sporos/Lineage.lean
077a2891066797454980460c06123e59002a466cd96d9acf07bdf20b56147a0b  formal/Sporos/LineageTest.lean
1ef4c7eaed4d75b4a6624773b3e7afc0860300589af22acd41a971af20c65617  formal/Sporos/LineageEval.lean
77b1702ae116e906ad10c2cc791d27a86148c1f6de3702119d8915504870d674  formal/Sporos/LineageAxioms.lean
0b1e87eef971eb250ebeaf1468496874d4db913d22d454e1f4f01dfc0aef60f5  claude/research/2026-12-07-n21-lineage-v2-prediction.md
```

The receipt hash and the final branch-tip hash are recorded after the signed
receipt commit and its CephFS byte verification.
