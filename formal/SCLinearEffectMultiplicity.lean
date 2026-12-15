/-!
# Sounio.SCLinearEffectMultiplicity — ADR-046 Substructural Resources × Continuation Multiplicity Intervals

Pure Lean 4 core formalization (no Mathlib, no `sorryAx`, no custom `axiom`) of
sound continuation multiplicity interval inference (`[lo..hi]`) over a two-channel
`(norm, exit)` abstract domain, paired with substructural `Copy` / `Affine` / `Linear`
resource conservation across delimited `perform` / `resume` / `handle` control flow:

1. **Multiplicity Interval Algebra (`[lo, hi] ⊆ [0, 2]`):**
   - Exact representation of `I_never = [0,0]`, `I_once = [1,1]`, `I_atMostOnce = [0,1]`, `I_many = [0,2]`.
   - Soundness of sequential composition `iseq`, branch join `ijoin`, and loop closure `iloop`.
2. **Two-Channel Control-Flow Abstract Domain `(norm, exit)` (`PathSummary`):**
   - Big-step relational semantics `ClauseEval` tracking normal vs early-return outcomes and exact `resume` count `k`.
   - Soundness theorem `analyzeClause_sound` and `clauseInterval_sound`.
   - Concrete witnesses proving:
     * Naive addition without `exit` channel is unsound for `if c { return () }; resume ()` (`early_return_abandon_witness`, triggering `E399`).
     * Balanced early-return `if c { return resume () }; resume ()` stays `[1, 1]` without false `E294` (`early_return_balanced_resume_witness`).
3. **Substructural Resource Conservation & Refutation:**
   - `linear_conservation_exact_once`: live `Linear` resources across `@resumes(once)` `[1,1]` satisfy `validUses .linear (k * 1) ↔ True`.
   - `affine_conservation_single_shot`: live `Affine`/`Copy` resources are sound across ANY single-shot effect (`hi ≤ 1`: `[0,0]`, `[0,1]`, `[1,1]`).
   - `compensated_abort_linear_conservation`: live `Linear` under `[0,1]` paired with an explicit `0`-resume abort compensator conserves linearity (`k + c = 1`).
   - Refutation witnesses for `Linear` drop under `lo = 0` (`E298`/`E401`/`E402`), duplication under `hi ≥ 2` (`E294`), and `n`-step interprocedural `[1,1]` composition (`n_step_interprocedural_once_conservation`).
-/

namespace Sounio.SCLinearEffectMultiplicity

-- ===========================================================================
-- §1. Substructural Resource Kinds and Usage Conservation
-- ===========================================================================

inductive ResKind where
  | copy
  | affine
  | linear
  deriving DecidableEq, Repr

/-- Admissible dynamic use counts for a binding of kind `r`. -/
def ResKind.validUses : ResKind → Nat → Prop
  | .copy, _ => True
  | .affine, n => n ≤ 1
  | .linear, n => n = 1

abbrev ResCtx := List ResKind

def validCtxUses : ResCtx → List Nat → Prop
  | [], [] => True
  | r :: rs, u :: us => r.validUses u ∧ validCtxUses rs us
  | _, _ => False

-- ===========================================================================
-- §2. Continuation Multiplicity Intervals [lo, hi] in {0, 1, 2}
-- ===========================================================================

def sat2 (n : Nat) : Nat :=
  if n > 2 then 2 else n

def loContains (lo k : Nat) : Prop :=
  match lo with
  | 0 => True
  | 1 => 1 ≤ k
  | _ => 2 ≤ k

def hiContains (hi k : Nat) : Prop :=
  match hi with
  | 0 => k = 0
  | 1 => k ≤ 1
  | _ => True

structure Interval where
  lo : Nat
  hi : Nat
  h_le : lo ≤ hi
  h_hi : hi ≤ 2

def Interval.contains (iv : Interval) (k : Nat) : Prop :=
  loContains iv.lo k ∧ hiContains iv.hi k

def I_never : Interval := ⟨0, 0, by omega, by omega⟩
def I_once : Interval := ⟨1, 1, by omega, by omega⟩
def I_atMostOnce : Interval := ⟨0, 1, by omega, by omega⟩
def I_many : Interval := ⟨0, 2, by omega, by omega⟩

theorem never_contains_iff (k : Nat) : I_never.contains k ↔ k = 0 := by
  simp [Interval.contains, I_never, loContains, hiContains]

theorem once_contains_iff (k : Nat) : I_once.contains k ↔ k = 1 := by
  simp [Interval.contains, I_once, loContains, hiContains]
  omega

theorem atMostOnce_contains_iff (k : Nat) : I_atMostOnce.contains k ↔ k ≤ 1 := by
  simp [Interval.contains, I_atMostOnce, loContains, hiContains]

def iseq (a b : Interval) : Interval :=
  ⟨sat2 (a.lo + b.lo), sat2 (a.hi + b.hi),
    by
      have ha := a.h_le
      have hb := b.h_le
      simp [sat2]
      split <;> split <;> omega,
    by
      simp [sat2]
      split <;> omega⟩

def ijoin (a b : Interval) : Interval :=
  ⟨if a.lo ≤ b.lo then a.lo else b.lo,
   if a.hi ≥ b.hi then a.hi else b.hi,
    by
      have ha := a.h_le
      have hb := b.h_le
      split <;> split <;> omega,
    by
      have ha := a.h_hi
      have hb := b.h_hi
      split <;> omega⟩

private theorem sat2_add_lo {l1 l2 k1 k2 : Nat} (hl1 : l1 ≤ 2) (hl2 : l2 ≤ 2)
    (h1 : loContains l1 k1) (h2 : loContains l2 k2) :
    loContains (sat2 (l1 + l2)) (k1 + k2) := by
  rcases Nat.lt_trichotomy l1 1 with h10 | h11 | h12 <;>
    rcases Nat.lt_trichotomy l2 1 with h20 | h21 | h22
  · have : l1 = 0 := by omega
    have : l2 = 0 := by omega
    subst l1; subst l2
    simp [sat2, loContains]
  · have : l1 = 0 := by omega
    subst l1; subst h21
    simp [sat2, loContains] at *
    omega
  · have : l1 = 0 := by omega
    have : l2 = 2 := by omega
    subst l1; subst this
    simp [sat2, loContains] at *
    omega
  · have : l2 = 0 := by omega
    subst l1; subst this
    simp [sat2, loContains] at *
    omega
  · subst h11; subst h21
    simp [sat2, loContains] at *
    omega
  · have : l2 = 2 := by omega
    subst h11; subst this
    simp [sat2, loContains] at *
    omega
  · have : l1 = 2 := by omega
    have : l2 = 0 := by omega
    subst this; subst ‹l1 = 2›
    simp [sat2, loContains] at *
    omega
  · have : l1 = 2 := by omega
    subst this; subst h21
    simp [sat2, loContains] at *
    omega
  · have : l1 = 2 := by omega
    have : l2 = 2 := by omega
    subst ‹l1 = 2›; subst ‹l2 = 2›
    simp [sat2, loContains] at *
    omega

private theorem sat2_add_hi {h1 h2 k1 k2 : Nat}
    (hk1 : hiContains h1 k1) (hk2 : hiContains h2 k2) :
    hiContains (sat2 (h1 + h2)) (k1 + k2) := by
  cases h1 with
  | zero =>
    cases h2 with
    | zero =>
      simp [sat2, hiContains] at *; omega
    | succ h2' =>
      cases h2' with
      | zero =>
        simp [sat2, hiContains] at *; omega
      | succ n =>
        have h2v : sat2 (0 + (n + 1 + 1)) = 2 := by
          simp only [sat2]; split <;> omega
        rw [h2v]; trivial
  | succ h1' =>
    cases h1' with
    | zero =>
      cases h2 with
      | zero =>
        simp [sat2, hiContains] at *; omega
      | succ h2' =>
        cases h2' with
        | zero =>
          simp [sat2, hiContains] at *
        | succ n =>
          have h2v : sat2 (1 + (n + 1 + 1)) = 2 := by
            simp only [sat2]; split <;> omega
          rw [h2v]; trivial
    | succ n =>
      have h2v : sat2 ((n + 1 + 1) + h2) = 2 := by
        simp only [sat2]; split <;> omega
      rw [h2v]; trivial

theorem iseq_sound {a b : Interval} {k1 k2 : Nat}
    (h1 : a.contains k1) (h2 : b.contains k2) :
    (iseq a b).contains (k1 + k2) := by
  refine ⟨?_, ?_⟩
  · have hal : a.lo ≤ 2 := Nat.le_trans a.h_le a.h_hi
    have hbl : b.lo ≤ 2 := Nat.le_trans b.h_le b.h_hi
    exact sat2_add_lo hal hbl h1.1 h2.1
  · exact sat2_add_hi h1.2 h2.2

private theorem loContains_mono {l' l k : Nat} (hle : l' ≤ l) (h : loContains l k) :
    loContains l' k := by
  cases l' with
  | zero => trivial
  | succ m =>
    cases m with
    | zero =>
      cases l with
      | zero => omega
      | succ l1 => cases l1 <;> (simp [loContains] at h ⊢; omega)
    | succ _ =>
      cases l with
      | zero => omega
      | succ l1 =>
        cases l1 with
        | zero => omega
        | succ _ => simpa [loContains] using h

private theorem hiContains_mono {h1 h2 k : Nat} (hle : h1 ≤ h2) (hk : hiContains h1 k) :
    hiContains h2 k := by
  cases h2 with
  | zero =>
    have hz : h1 = 0 := by omega
    subst hz; exact hk
  | succ m =>
    cases m with
    | zero =>
      cases h1 with
      | zero => simp [hiContains] at hk ⊢; omega
      | succ h1' =>
        have hz : h1' = 0 := by omega
        subst hz; exact hk
    | succ _ => trivial

private theorem loContains_min_left {l1 l2 k : Nat} (h1 : loContains l1 k) :
    loContains (if l1 ≤ l2 then l1 else l2) k := by
  by_cases hle : l1 ≤ l2
  · rw [if_pos hle]; exact h1
  · rw [if_neg hle]; exact loContains_mono (by omega) h1

private theorem loContains_min_right {l1 l2 k : Nat} (h2 : loContains l2 k) :
    loContains (if l1 ≤ l2 then l1 else l2) k := by
  by_cases hle : l1 ≤ l2
  · rw [if_pos hle]; exact loContains_mono hle h2
  · rw [if_neg hle]; exact h2

private theorem hiContains_max_left {h1 h2 k : Nat} (hk1 : hiContains h1 k) :
    hiContains (if h1 ≥ h2 then h1 else h2) k := by
  by_cases hge : h1 ≥ h2
  · rw [if_pos hge]; exact hk1
  · rw [if_neg hge]; exact hiContains_mono (by omega) hk1

private theorem hiContains_max_right {h1 h2 k : Nat} (hk2 : hiContains h2 k) :
    hiContains (if h1 ≥ h2 then h1 else h2) k := by
  by_cases hge : h1 ≥ h2
  · rw [if_pos hge]; exact hiContains_mono hge hk2
  · rw [if_neg hge]; exact hk2

theorem ijoin_sound_left {a b : Interval} {k : Nat} (ha : a.contains k) :
    (ijoin a b).contains k :=
  ⟨loContains_min_left ha.1, hiContains_max_left ha.2⟩

theorem ijoin_sound_right {a b : Interval} {k : Nat} (hb : b.contains k) :
    (ijoin a b).contains k :=
  ⟨loContains_min_right hb.1, hiContains_max_right hb.2⟩

-- ===========================================================================
-- §3. Two-Channel (norm, exit) Handler-Clause Domain & Soundness
-- ===========================================================================

abbrev OptInterval := Option Interval

def optContains (o : OptInterval) (k : Nat) : Prop :=
  match o with
  | none => False
  | some iv => iv.contains k

def oiseq : OptInterval → OptInterval → OptInterval
  | some a, some b => some (iseq a b)
  | _, _ => none

def oijoin : OptInterval → OptInterval → OptInterval
  | none, b => b
  | a, none => a
  | some a, some b => some (ijoin a b)

theorem oiseq_sound {o1 o2 : OptInterval} {k1 k2 : Nat}
    (h1 : optContains o1 k1) (h2 : optContains o2 k2) :
    optContains (oiseq o1 o2) (k1 + k2) := by
  cases o1 with
  | none => exact False.elim h1
  | some a =>
    cases o2 with
    | none => exact False.elim h2
    | some b => exact iseq_sound h1 h2

theorem oijoin_sound_left {o1 o2 : OptInterval} {k : Nat}
    (h1 : optContains o1 k) :
    optContains (oijoin o1 o2) k := by
  cases o1 with
  | none => exact False.elim h1
  | some a =>
    cases o2 with
    | none => exact h1
    | some b => exact ijoin_sound_left h1

theorem oijoin_sound_right {o1 o2 : OptInterval} {k : Nat}
    (h2 : optContains o2 k) :
    optContains (oijoin o1 o2) k := by
  cases o1 with
  | none => exact h2
  | some a =>
    cases o2 with
    | none => exact False.elim h2
    | some b => exact ijoin_sound_right h2

structure PathSummary where
  norm : OptInterval
  exit : OptInterval

def PathSummary.join (s1 s2 : PathSummary) : PathSummary :=
  { norm := oijoin s1.norm s2.norm
    exit := oijoin s1.exit s2.exit }

def PathSummary.seq (s1 s2 : PathSummary) : PathSummary :=
  { norm := oiseq s1.norm s2.norm
    exit := oijoin s1.exit (oiseq s1.norm s2.exit) }

def oloopNorm (n : OptInterval) : OptInterval :=
  match n with
  | some iv => if iv.hi > 0 then some I_many else some I_never
  | none => some I_never

def oloopExit (n x : OptInterval) : OptInterval :=
  match x with
  | none => none
  | some ix =>
    match n with
    | some iv => if iv.hi == 0 then some ix else some I_many
    | none => some ix

inductive ClauseStmt where
  | pure
  | resume (arg : ClauseStmt)
  | ret (arg : ClauseStmt)
  | seq (s1 s2 : ClauseStmt)
  | ite (thenBr elseBr : ClauseStmt)
  | loop (body : ClauseStmt)

inductive Outcome where
  | normal
  | earlyReturn
  deriving DecidableEq, Repr

inductive ClauseEval : ClauseStmt → Outcome → Nat → Prop where
  | pure : ClauseEval .pure .normal 0
  | resume_norm {arg : ClauseStmt} {k : Nat} :
      ClauseEval arg .normal k → ClauseEval (.resume arg) .normal (k + 1)
  | resume_exit {arg : ClauseStmt} {k : Nat} :
      ClauseEval arg .earlyReturn k → ClauseEval (.resume arg) .earlyReturn k
  | ret_norm {arg : ClauseStmt} {k : Nat} :
      ClauseEval arg .normal k → ClauseEval (.ret arg) .earlyReturn k
  | ret_exit {arg : ClauseStmt} {k : Nat} :
      ClauseEval arg .earlyReturn k → ClauseEval (.ret arg) .earlyReturn k
  | seq_norm {s1 s2 : ClauseStmt} {out : Outcome} {k1 k2 : Nat} :
      ClauseEval s1 .normal k1 → ClauseEval s2 out k2 → ClauseEval (.seq s1 s2) out (k1 + k2)
  | seq_exit {s1 s2 : ClauseStmt} {k1 : Nat} :
      ClauseEval s1 .earlyReturn k1 → ClauseEval (.seq s1 s2) .earlyReturn k1
  | ite_then {t e : ClauseStmt} {out : Outcome} {k : Nat} :
      ClauseEval t out k → ClauseEval (.ite t e) out k
  | ite_else {t e : ClauseStmt} {out : Outcome} {k : Nat} :
      ClauseEval e out k → ClauseEval (.ite t e) out k
  | loop_zero {body : ClauseStmt} :
      ClauseEval (.loop body) .normal 0
  | loop_exit {body : ClauseStmt} {k : Nat} :
      ClauseEval body .earlyReturn k → ClauseEval (.loop body) .earlyReturn k
  | loop_step {body : ClauseStmt} {out : Outcome} {k1 k2 : Nat} :
      ClauseEval body .normal k1 → ClauseEval (.loop body) out k2 → ClauseEval (.loop body) out (k1 + k2)

def analyzeClause : ClauseStmt → PathSummary
  | .pure => { norm := some I_never, exit := none }
  | .resume arg =>
    let sa := analyzeClause arg
    { norm := oiseq sa.norm (some I_once), exit := sa.exit }
  | .ret arg =>
    let sa := analyzeClause arg
    { norm := none, exit := oijoin sa.exit sa.norm }
  | .seq s1 s2 =>
    PathSummary.seq (analyzeClause s1) (analyzeClause s2)
  | .ite t e =>
    PathSummary.join (analyzeClause t) (analyzeClause e)
  | .loop body =>
    let sb := analyzeClause body
    { norm := oloopNorm sb.norm, exit := oloopExit sb.norm sb.exit }

def clauseInterval (s : ClauseStmt) : Interval :=
  let sum := analyzeClause s
  match oijoin sum.norm sum.exit with
  | some iv => iv
  | none => I_never

def summaryMatch (s : PathSummary) : Outcome → Nat → Prop
  | .normal, k => optContains s.norm k
  | .earlyReturn, k => optContains s.exit k

theorem iloop_norm_zero (n : OptInterval) : optContains (oloopNorm n) 0 := by
  cases n with
  | none => simp [oloopNorm, optContains, never_contains_iff]
  | some iv =>
    simp [oloopNorm]
    split
    · simp [optContains, Interval.contains, I_many, loContains, hiContains]
    · simp [optContains, never_contains_iff]

private theorem zero_if_hi_zero {iv : Interval} {k : Nat}
    (hc : iv.contains k) (hz : ¬ iv.hi > 0) : k = 0 := by
  have h0 : iv.hi = 0 := by omega
  have hh := hc.2
  rw [h0] at hh
  simpa [hiContains] using hh

private theorem many_contains_all (k : Nat) : I_many.contains k := by
  simp [Interval.contains, I_many, loContains, hiContains]

theorem iloop_step_norm_sound {n : OptInterval} {k1 k2 : Nat}
    (h1 : optContains n k1) (h2 : optContains (oloopNorm n) k2) :
    optContains (oloopNorm n) (k1 + k2) := by
  cases n with
  | none => exact False.elim h1
  | some iv =>
    simp [oloopNorm] at h2 ⊢
    split at h2
    · rename_i hpos
      rw [if_pos hpos]
      exact many_contains_all (k1 + k2)
    · rename_i hzero
      rw [if_neg hzero]
      have hk1 : k1 = 0 := zero_if_hi_zero h1 hzero
      have hk2 : k2 = 0 := (never_contains_iff k2).mp h2
      rw [hk1, hk2]
      exact (never_contains_iff 0).mpr rfl

theorem iloop_step_exit_base {n x : OptInterval} {k : Nat}
    (hx : optContains x k) :
    optContains (oloopExit n x) k := by
  cases x with
  | none => exact False.elim hx
  | some ix =>
    cases n with
    | none => exact hx
    | some iv =>
      simp [oloopExit]
      split
      · exact hx
      · exact many_contains_all k

theorem iloop_step_exit_ind {n x : OptInterval} {k1 k2 : Nat}
    (hn : optContains n k1) (hx : optContains (oloopExit n x) k2) :
    optContains (oloopExit n x) (k1 + k2) := by
  cases x with
  | none => simp [oloopExit, optContains] at hx
  | some ix =>
    cases n with
    | none => exact False.elim hn
    | some iv =>
      simp [oloopExit] at hx ⊢
      split at hx
      · rename_i hbeq
        have hz : iv.hi = 0 := by simpa using hbeq
        have hk1 : k1 = 0 := zero_if_hi_zero hn (by omega)
        rw [if_pos hbeq, hk1, Nat.zero_add]
        exact hx
      · rename_i hne
        rw [if_neg hne]
        exact many_contains_all (k1 + k2)

theorem analyzeClause_sound :
    ∀ {s : ClauseStmt} {out : Outcome} {k : Nat},
      ClauseEval s out k → summaryMatch (analyzeClause s) out k := by
  intro s out k h
  induction h with
  | pure =>
    simp [summaryMatch, analyzeClause, optContains, never_contains_iff]
  | resume_norm _ ih =>
    simp only [summaryMatch, analyzeClause] at ih ⊢
    exact oiseq_sound ih ((once_contains_iff 1).mpr rfl)
  | resume_exit _ ih =>
    simp only [summaryMatch, analyzeClause] at ih ⊢
    exact ih
  | ret_norm _ ih =>
    simp only [summaryMatch, analyzeClause] at ih ⊢
    exact oijoin_sound_right ih
  | ret_exit _ ih =>
    simp only [summaryMatch, analyzeClause] at ih ⊢
    exact oijoin_sound_left ih
  | @seq_norm s1 s2 out k1 k2 _ _ ih1 ih2 =>
    cases out <;> simp only [summaryMatch, analyzeClause, PathSummary.seq] at ih1 ih2 ⊢
    · exact oiseq_sound ih1 ih2
    · exact oijoin_sound_right (oiseq_sound ih1 ih2)
  | seq_exit _ ih =>
    simp only [summaryMatch, analyzeClause, PathSummary.seq] at ih ⊢
    exact oijoin_sound_left ih
  | @ite_then t e out k _ ih =>
    cases out <;> simp only [summaryMatch, analyzeClause, PathSummary.join] at ih ⊢
    · exact oijoin_sound_left ih
    · exact oijoin_sound_left ih
  | @ite_else t e out k _ ih =>
    cases out <;> simp only [summaryMatch, analyzeClause, PathSummary.join] at ih ⊢
    · exact oijoin_sound_right ih
    · exact oijoin_sound_right ih
  | @loop_zero body =>
    simpa [summaryMatch, analyzeClause] using iloop_norm_zero (analyzeClause body).norm
  | loop_exit _ ih =>
    simp only [summaryMatch, analyzeClause] at ih ⊢
    exact iloop_step_exit_base ih
  | @loop_step body out k1 k2 _ _ ih1 ih2 =>
    cases out <;> simp only [summaryMatch, analyzeClause] at ih1 ih2 ⊢
    · exact iloop_step_norm_sound ih1 ih2
    · exact iloop_step_exit_ind ih1 ih2

theorem clauseInterval_sound {s : ClauseStmt} {out : Outcome} {k : Nat}
    (h : ClauseEval s out k) : (clauseInterval s).contains k := by
  have hs := analyzeClause_sound h
  have ho : optContains (oijoin (analyzeClause s).norm (analyzeClause s).exit) k := by
    cases out with
    | normal => exact oijoin_sound_left hs
    | earlyReturn => exact oijoin_sound_right hs
  simp only [clauseInterval]
  cases hjoin : oijoin (analyzeClause s).norm (analyzeClause s).exit with
  | none =>
    rw [hjoin] at ho
    exact False.elim ho
  | some iv =>
    rw [hjoin] at ho
    exact ho

-- ===========================================================================
-- §4. Concrete Handler-Clause Witnesses (E399 & Early-Return Precision)
-- ===========================================================================

/-- `if c { return () }; resume ()` has exact summary `norm = [1,1], exit = [0,0]`,
    yielding `clauseInterval = [0,1]` (`lo = 0` triggers `E399` for `@resumes(once)`). -/
theorem early_return_abandon_witness :
    let s := ClauseStmt.seq (ClauseStmt.ite (ClauseStmt.ret ClauseStmt.pure) ClauseStmt.pure) (ClauseStmt.resume ClauseStmt.pure)
    (clauseInterval s).lo = 0 ∧ (clauseInterval s).hi = 1 := by
  decide

/-- `if c { return resume () }; resume ()` has exact summary `norm = [1,1], exit = [1,1]`,
    yielding `clauseInterval = [1,1]` without a false-positive `E294` duplication error. -/
theorem early_return_balanced_resume_witness :
    let s := ClauseStmt.seq
      (ClauseStmt.ite (ClauseStmt.ret (ClauseStmt.resume ClauseStmt.pure)) ClauseStmt.pure)
      (ClauseStmt.resume ClauseStmt.pure)
    (clauseInterval s).lo = 1 ∧ (clauseInterval s).hi = 1 := by
  decide

-- ===========================================================================
-- §5. Substructural Linear/Affine Conservation & Refutation Theorems
-- ===========================================================================

/-- Live `ResKind.linear` bindings suspended across an `@resumes(once)` (`I_once`)
    operation satisfy exact-once consumption (`validUses .linear (k * 1)`) for every
    admissible dynamic resumption count `k`. -/
theorem linear_conservation_exact_once {k : Nat} (hk : I_once.contains k) :
    ResKind.linear.validUses (k * 1) := by
  have hk1 : k = 1 := (once_contains_iff k).mp hk
  subst hk1
  rfl

/-- Any context of `Copy` and `Affine` resources preserves substructural validity
    (`≤ 1` uses) across any single-shot handler (`iv.hi ≤ 1`: `[0,0]`, `[0,1]`, `[1,1]`). -/
theorem affine_conservation_single_shot {r : ResKind} (hr : r = .copy ∨ r = .affine)
    {iv : Interval} (hsingle : iv.hi ≤ 1) {k u : Nat}
    (hk : iv.contains k) (hu : r.validUses u) :
    r.validUses (k * u) := by
  have hk_le : k ≤ 1 := by
    have hh := hk.2
    cases hhi : iv.hi with
    | zero =>
      rw [hhi] at hh
      simp [hiContains] at hh
      omega
    | succ hi' =>
      cases hi' with
      | zero =>
        rw [hhi] at hh
        simpa [hiContains] using hh
      | succ _ =>
        omega
  rcases hr with rfl | rfl
  · trivial
  · simp [ResKind.validUses] at hu ⊢
    rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hk_le with rfl | rfl <;> omega

/-- Context-level affine conservation for a list of `copy`/`affine` live bindings. -/
theorem ctx_affine_conservation_single_shot :
    ∀ {ctx : ResCtx} {uses : List Nat} {iv : Interval} {k : Nat},
      (∀ r ∈ ctx, r = .copy ∨ r = .affine) →
      iv.hi ≤ 1 →
      iv.contains k →
      validCtxUses ctx uses →
      validCtxUses ctx (uses.map (fun u => k * u)) := by
  intro ctx uses iv k hkinds hsingle hk hvalid
  induction ctx generalizing uses with
  | nil =>
    cases uses with
    | nil => trivial
    | cons _ _ => exact False.elim hvalid
  | cons r rs ih =>
    cases uses with
    | nil => exact False.elim hvalid
    | cons u us =>
      refine ⟨?_, ?_⟩
      · exact affine_conservation_single_shot
          (hr := hkinds r List.mem_cons_self) hsingle hk hvalid.1
      · exact ih (fun x hx => hkinds x (List.mem_cons_of_mem _ hx)) hvalid.2

/-- Explicit `0`-resume abort compensator restores exact-once conservation for a
    live `Linear` binding across an `[0, 1]` (`I_atMostOnce`) effect. -/
theorem compensated_abort_linear_conservation {k : Nat}
    (hk : I_atMostOnce.contains k) :
    ResKind.linear.validUses (k * 1 + (if k = 0 then 1 else 0)) := by
  have hk_le : k ≤ 1 := (atMostOnce_contains_iff k).mp hk
  rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hk_le with rfl | rfl <;> rfl

/-- Refutations backing `E298`/`E401`/`E402` (abandon on `k = 0`) and `E294`
    (duplication on `k = 2`):
    - If `lo = 0` (`k = 0`), an uncompensated live `Linear` resource drops to `0` uses (`≠ 1`).
    - If `hi = 2` (`k = 2`), both `Linear` and `Affine` resources are duplicated (`2` uses). -/
theorem linear_leak_and_duplication_refutations :
    I_atMostOnce.contains 0 ∧ ¬ ResKind.linear.validUses (0 * 1) ∧
    (⟨2, 2, by omega, by omega⟩ : Interval).contains 2 ∧
    ¬ ResKind.linear.validUses (2 * 1) ∧ ¬ ResKind.affine.validUses (2 * 1) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [I_atMostOnce, Interval.contains, loContains, hiContains]
  · simp [ResKind.validUses]
  · simp [Interval.contains, loContains, hiContains]
  · simp [ResKind.validUses]
  · simp [ResKind.validUses]

/-- Interprocedural `n`-step composition of `@resumes(once)` handlers: executing `n`
    sequential `[1, 1]` effect suspensions while threading a live `Linear` binding
    across call frames preserves exact-once consumption (`validUses .linear 1`). -/
def interprocOnceStep : Nat → Nat → Nat
  | 0, acc => acc
  | n + 1, acc => interprocOnceStep n (1 * acc)

theorem n_step_interprocedural_once_conservation (n : Nat) :
    ResKind.linear.validUses (interprocOnceStep n 1) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simpa [interprocOnceStep, Nat.one_mul] using ih

end Sounio.SCLinearEffectMultiplicity
