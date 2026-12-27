import Init.Data.Rat

/-!
  SCSelective.lean — ADR-038 Core CI Mechanization (zero Mathlib, zero `Classical.choice`):
    1. Two-layer selective epistemic typing (`α`): conservative source-footprint
       gating, `IncompleteSelection` on discarding correlated rejected units, and
       two-stage re-measurement separation (`fixed-unit` accepted vs `cohort` refused).
    2. `α × γ` exact `Rat` kernel proof on `adrCov`: global BLUE `(2/3,-1/3,2/3)`
       is orthogonal to shift-invariant QC cuts (`0` covariance), whereas sequential
       scalar summary `(1/2,0,1/2)` leaks `-1/2` covariance; a rank-2 column-space
       summary spans `wBlue` with `1/3` variance & `0` bias.
    3. `β` Forward-Backward Certified Reachability Tubes:
       `tube_disjoint_falsifies_trajectory` + exact cancellation of source-indexed
       integer affine noise across reversible shears (`affine_backward_exact`)
       versus Moore interval wrapping blowup (`moore_width_doubles`).

  Strict axiom policy: `#print axioms` subset of `{propext, Quot.sound}` only.
-/

namespace Sounio.SCSelective

/-! ## 1. Pillar 1 (`α`): Two-Layer Selective Typing & Filtering Soundness -/

inductive SelEvent where
  | unselected
  | polyhedral (isShiftInvariantContrast : Bool)
  | incomplete
  | opaquePred
deriving DecidableEq, Repr

structure SelectedValue where
  dataSources : List Nat
  selSources  : List Nat
  event       : SelEvent
  isGlobalBlue : Bool
deriving DecidableEq, Repr

inductive FuseVerdict where
  | accepted
  | refusedSharedSource
  | refusedIncompleteFilter
  | refusedOpaqueSelection
deriving DecidableEq, Repr

def anyShared (a b : List Nat) : Bool :=
  a.any (fun s => b.contains s)

def admitUnconditionedFuse (v : SelectedValue) : FuseVerdict :=
  match v.event with
  | .unselected =>
      if anyShared v.dataSources v.selSources then .refusedSharedSource else .accepted
  | .polyhedral isContrast =>
      if !anyShared v.dataSources v.selSources then .accepted
      else if isContrast && v.isGlobalBlue then .accepted
      else .refusedSharedSource
  | .incomplete =>
      if anyShared v.dataSources v.selSources then .refusedIncompleteFilter
      else .refusedSharedSource
  | .opaquePred =>
      .refusedOpaqueSelection

theorem fuse_unselected_sound {v : SelectedValue}
    (h : admitUnconditionedFuse v = .accepted) :
    anyShared v.dataSources v.selSources = false ∨
      (v.event = .polyhedral true ∧ v.isGlobalBlue = true) := by
  cases hev : v.event with
  | unselected =>
      simp [admitUnconditionedFuse, hev] at h
      by_cases hs : anyShared v.dataSources v.selSources = true
      · simp [hs] at h
      · have hf : anyShared v.dataSources v.selSources = false := by
          cases hval : anyShared v.dataSources v.selSources <;> simp_all
        exact Or.inl hf
  | polyhedral isC =>
      simp [admitUnconditionedFuse, hev] at h
      by_cases hs : anyShared v.dataSources v.selSources = true
      · simp [hs] at h
        right
        exact ⟨by simp [h.1], h.2⟩
      · have hf : anyShared v.dataSources v.selSources = false := by
          cases hval : anyShared v.dataSources v.selSources <;> simp_all
        exact Or.inl hf
  | incomplete =>
      simp [admitUnconditionedFuse, hev] at h
      by_cases hs : anyShared v.dataSources v.selSources = true <;> simp [hs] at h
  | opaquePred =>
      simp [admitUnconditionedFuse, hev] at h

/-- When `filter` discards rejected units `rej` sharing an error source with
    survivors `surv`, the sample degrades to `incomplete` and unconditioned fusion refuses. -/
def filterWithSharedCheck (surv rej selSources : List Nat) (isGlobalBlue : Bool) : SelectedValue :=
  if anyShared surv rej then
    { dataSources := surv, selSources := selSources, event := .incomplete, isGlobalBlue := isGlobalBlue }
  else
    { dataSources := surv, selSources := selSources, event := .polyhedral false, isGlobalBlue := isGlobalBlue }

theorem filter_discard_shared_calibrator_refused
    (surv rej selSources : List Nat) (isGlobalBlue : Bool)
    (hshare : anyShared surv rej = true)
    (hsel : anyShared surv selSources = true) :
    admitUnconditionedFuse (filterWithSharedCheck surv rej selSources isGlobalBlue) =
      .refusedIncompleteFilter := by
  simp [filterWithSharedCheck, hshare, admitUnconditionedFuse, hsel]

/-- Two-stage re-measurement theorem:
    Source `0` = biology `η`, source `1` = stage-1 assay noise `ε₁`, source `2` = stage-2 noise `ε₂`.
    Fixed-unit assay #2 (`[2]`) is disjoint from `[1]` (`accepted`); cohort estimand (`[0,2]`)
    shares `η` with `[0,1]` (`refusedSharedSource`). -/
def stage2Individual : SelectedValue :=
  { dataSources := [2], selSources := [1], event := .polyhedral false, isGlobalBlue := true }

def stage2Cohort : SelectedValue :=
  { dataSources := [0, 2], selSources := [0, 1], event := .polyhedral false, isGlobalBlue := true }

theorem two_stage_individual_accepted :
    admitUnconditionedFuse stage2Individual = .accepted := by decide

theorem two_stage_cohort_refused :
    admitUnconditionedFuse stage2Cohort = .refusedSharedSource := by decide

/-! ## 2. Pillar 2 (`α × γ`): Exact `Rat` Kernel Witness on `adrCov` & Rank-2 Summary -/

abbrev Vec3 := Rat × Rat × Rat
abbrev Vec2 := Rat × Rat

def dot3 (x y : Vec3) : Rat := x.1 * y.1 + x.2.1 * y.2.1 + x.2.2 * y.2.2

/-- Map observation weights to source sensitivities for `U, U+V+T, V`. -/
def errSens (w : Vec3) : Vec3 := (w.1 + w.2.1, w.2.1 + w.2.2, w.2.1)
def cov3 (x y : Vec3) : Rat := dot3 (errSens x) (errSens y)

def wBlue : Vec3 := (2/3, -1/3, 2/3)
def wSeq  : Vec3 := (1/2, 0, 1/2)
def fQC   : Vec3 := (1, -1, 0)

theorem adr038_qc_contrast_zero_on_joint :
    dot3 (1, 1, 1) fQC = 0 ∧
    cov3 wBlue wBlue = 1/3 ∧
    cov3 fQC wBlue = 0 := by decide +kernel

theorem adr038_qc_contrast_nonzero_on_seq :
    cov3 wSeq wSeq = 1/2 ∧
    cov3 fQC wSeq = -1/2 := by decide +kernel

def colBg0 : Vec3 := (1, 0, 1)
def colBg1 : Vec3 := (0, 1, 0)

def linComb2 (z : Vec2) (u v : Vec3) : Vec3 :=
  (z.1 * u.1 + z.2 * v.1, z.1 * u.2.1 + z.2 * v.2.1, z.1 * u.2.2 + z.2 * v.2.2)

theorem adr038_rank2_summary_hits_blue :
    linComb2 (2/3, -1/3) colBg0 colBg1 = wBlue ∧
    cov3 (linComb2 (2/3, -1/3) colBg0 colBg1) (linComb2 (2/3, -1/3) colBg0 colBg1) = 1/3 ∧
    cov3 fQC (linComb2 (2/3, -1/3) colBg0 colBg1) = 0 := by decide +kernel

/-! ## 3. Pillar 3 (`β`): Forward-Backward Certified Reachability Tubes -/

/-- Iterate a step function `n` times. -/
def iterN {α : Type} (f : α → α) : Nat → α → α
  | 0, x => x
  | n + 1, x => iterN f n (f x)

theorem iterN_succ_right {α : Type} (f : α → α) (n : Nat) (x : α) :
    iterN f (n + 1) x = f (iterN f n x) := by
  induction n generalizing x with
  | zero => rfl
  | succ m ih => exact ih (f x)

theorem iterN_add {α : Type} (f : α → α) (a b : Nat) (x : α) :
    iterN f (a + b) x = iterN f b (iterN f a x) := by
  induction b with
  | zero => simp [iterN]
  | succ b ih =>
      rw [← Nat.add_assoc, iterN_succ_right, iterN_succ_right, ih]

theorem iterN_inv_cancel {α : Type} (f g : α → α)
    (hinv : ∀ s, g (f s) = s) : ∀ n s, iterN g n (iterN f n s) = s
  | 0, _ => rfl
  | n + 1, s => by
      change iterN g (n + 1) (iterN f (n + 1) s) = s
      rw [iterN_succ_right f n s]
      have hstep : iterN g (n + 1) (f (iterN f n s)) = iterN g n (g (f (iterN f n s))) := rfl
      rw [hstep, hinv]
      exact iterN_inv_cancel f g hinv n s

/-- **Certified Trajectory Falsification Theorem (`tube_disjoint_falsifies_trajectory`):**
    If `fwdEncl k` is a sound outer approximation of `F^k(E₀)` and `bwdEncl (T - k)`
    is a sound outer approximation of `F_inv^(T - k)(E_T)`, then disjointness at ANY
    midpoint `k ≤ T` proves that no `s₀ ∈ E₀` reaches `E_T` in `T` steps. -/
theorem tube_disjoint_falsifies_trajectory {S : Type}
    (F F_inv : S → S) (hinv : ∀ s, F_inv (F s) = s)
    (E0 ET : S → Prop)
    (fwdEncl bwdEncl : Nat → S → Prop)
    (hfwd : ∀ k s0, E0 s0 → fwdEncl k (iterN F k s0))
    (hbwd : ∀ m sT, ET sT → bwdEncl m (iterN F_inv m sT))
    {k T : Nat} (hle : k ≤ T)
    (hdisj : ∀ s, ¬ (fwdEncl k s ∧ bwdEncl (T - k) s)) :
    ¬ ∃ s0, E0 s0 ∧ ET (iterN F T s0) := by
  rintro ⟨s0, h0, hT⟩
  have hsplit : k + (T - k) = T := Nat.add_sub_of_le hle
  have heq_fwd : iterN F T s0 = iterN F (T - k) (iterN F k s0) := by
    have hcongr : iterN F T s0 = iterN F (k + (T - k)) s0 :=
      congrArg (fun n => iterN F n s0) hsplit.symm
    rw [hcongr]
    exact iterN_add F k (T - k) s0
  have hmid : iterN F_inv (T - k) (iterN F T s0) = iterN F k s0 := by
    rw [heq_fwd]
    exact iterN_inv_cancel F F_inv hinv (T - k) (iterN F k s0)
  have hf_k : fwdEncl k (iterN F k s0) := hfwd k s0 h0
  have hb_k : bwdEncl (T - k) (iterN F_inv (T - k) (iterN F T s0)) :=
    hbwd (T - k) (iterN F T s0) hT
  rw [hmid] at hb_k
  exact hdisj (iterN F k s0) ⟨hf_k, hb_k⟩

structure Aff1 where
  c0 : Int
  c1 : Int
deriving DecidableEq, Repr

def affAdd (a b : Aff1) : Aff1 := ⟨a.c0 + b.c0, a.c1 + b.c1⟩
def affSub (a b : Aff1) : Aff1 := ⟨a.c0 - b.c0, a.c1 - b.c1⟩
def affWidth (a : Aff1) : Int := if a.c1 ≥ 0 then a.c1 else -a.c1

theorem affine_backward_exact (x y : Aff1) :
    affSub (affAdd x y) y = x := by
  cases x; cases y
  simp [affAdd, affSub]

structure MooreIv where
  lo : Int
  hi : Int
deriving DecidableEq, Repr

def mooreAdd (a b : MooreIv) : MooreIv := ⟨a.lo + b.lo, a.hi + b.hi⟩
def mooreSub (a b : MooreIv) : MooreIv := ⟨a.lo - b.hi, a.hi - b.lo⟩
def mooreWidth (a : MooreIv) : Int := a.hi - a.lo

theorem moore_width_doubles (x y : MooreIv) :
    mooreWidth (mooreSub (mooreAdd x y) y) = mooreWidth x + 2 * mooreWidth y := by
  simp [mooreWidth, mooreSub, mooreAdd]
  omega

theorem sol_corrupt_affine_disjoint_moore_overlaps :
    let x : Aff1 := ⟨21, 2⟩
    let y : Aff1 := ⟨10, 3⟩
    let xRec := affSub (affAdd x y) y
    let mx : MooreIv := ⟨19, 23⟩
    let my : MooreIv := ⟨7, 13⟩
    let mxRec := mooreSub (mooreAdd mx my) my
    let bwdTrue : MooreIv := ⟨20, 24⟩
    let bwdCorrupt : MooreIv := ⟨14, 18⟩
    (xRec.c0 - affWidth xRec ≤ bwdTrue.hi ∧ bwdTrue.lo ≤ xRec.c0 + affWidth xRec) ∧
    (bwdCorrupt.hi < xRec.c0 - affWidth xRec) ∧
    (mxRec.lo ≤ bwdCorrupt.hi ∧ bwdCorrupt.lo ≤ mxRec.hi) := by
  refine ⟨?_, ?_, ?_⟩
  · decide
  · decide
  · decide

/-! ## 4. Pillar 4: ADR-040 Event-Preserving vs Source-Only Selective Typing & 4-Outcome Rademacher Pair -/

inductive SelEventClass where
  | unselected
  | symmetricAncillaryContrast
  | asymmetricLocationThreshold
  | nonlinearOpaque
deriving DecidableEq, Repr

inductive EventFuseVerdict where
  | accepted
  | refusedE361CenteredAndCov
  | refusedE365ConditionalCovOnly
  | refusedE363Opaque
deriving DecidableEq, Repr

def admitEventPreservingFuse (ev : SelEventClass) (hasSharedSource covJustified fullMomentsJustified : Bool) :
    EventFuseVerdict :=
  match ev with
  | .nonlinearOpaque => .refusedE363Opaque
  | .symmetricAncillaryContrast =>
      if !hasSharedSource || fullMomentsJustified || covJustified then .accepted
      else .refusedE365ConditionalCovOnly
  | .asymmetricLocationThreshold =>
      if !hasSharedSource || fullMomentsJustified then .accepted
      else .refusedE361CenteredAndCov
  | .unselected =>
      if !hasSharedSource || fullMomentsJustified then .accepted
      else .refusedE361CenteredAndCov

def radOutcomes : List (Int × Int) :=
  [(-1, -1), (-1, 1), (1, -1), (1, 1)]

def condKeep (P : Int × Int → Bool) : List (Int × Int) :=
  radOutcomes.filter P

def condMean1 (xs : List (Int × Int)) : Rat :=
  let s : Int := xs.foldl (fun acc p => acc + p.1) 0
  (s : Rat) / (xs.length : Rat)

def condMean2 (xs : List (Int × Int)) : Rat :=
  let s : Int := xs.foldl (fun acc p => acc + p.2) 0
  (s : Rat) / (xs.length : Rat)

def condVar1 (xs : List (Int × Int)) : Rat :=
  let m1 := condMean1 xs
  let s : Rat := xs.foldl (fun acc p => acc + ((p.1 : Rat) - m1) * ((p.1 : Rat) - m1)) 0
  s / (xs.length : Rat)

def condVar2 (xs : List (Int × Int)) : Rat :=
  let m2 := condMean2 xs
  let s : Rat := xs.foldl (fun acc p => acc + ((p.2 : Rat) - m2) * ((p.2 : Rat) - m2)) 0
  s / (xs.length : Rat)

def condCov12 (xs : List (Int × Int)) : Rat :=
  let m1 := condMean1 xs
  let m2 := condMean2 xs
  let s : Rat := xs.foldl (fun acc p => acc + ((p.1 : Rat) - m1) * ((p.2 : Rat) - m2)) 0
  s / (xs.length : Rat)

def thetaRad : Int := 15

def eventOrGt15 (e : Int × Int) : Bool :=
  decide (thetaRad + e.1 > 15) || decide (thetaRad + e.2 > 15)

def eventEq (e : Int × Int) : Bool :=
  decide (thetaRad + e.1 == thetaRad + e.2)

theorem rademacher_prior_centered_and_uncorrelated :
    condMean1 radOutcomes = 0 ∧
    condMean2 radOutcomes = 0 ∧
    condCov12 radOutcomes = 0 := by
  decide +kernel

theorem rademacher_or_gt15_breaks_mean_and_cov :
    let kept := condKeep eventOrGt15
    kept.length = 3 ∧
    condMean1 kept = 1/3 ∧
    condMean2 kept = 1/3 ∧
    condCov12 kept = -4/9 := by
  decide +kernel

theorem rademacher_eq_preserves_mean_shifts_cov_plus1 :
    let kept := condKeep eventEq
    kept.length = 2 ∧
    condMean1 kept = 0 ∧
    condMean2 kept = 0 ∧
    condCov12 kept = 1 ∧
    (condVar1 kept + condVar2 kept + 2 * condCov12 kept) / 4 = 1 := by
  decide +kernel

theorem symmetric_event_pair_sum_zero (P : Int × Int → Bool) (e1 e2 : Int)
    (hsym : P (-e1, -e2) = P (e1, e2)) :
    (if P (e1, e2) then e1 else 0) + (if P (-e1, -e2) then -e1 else 0) = 0 ∧
    (if P (e1, e2) then e2 else 0) + (if P (-e1, -e2) then -e2 else 0) = 0 := by
  rw [hsym]
  cases hp : P (e1, e2)
  · simp [hp]
  · simp [hp]
    constructor <;> omega

theorem no_source_only_classifier_separates_rademacher_pair :
    ¬ ∃ f : List Nat → List Nat → Bool → Bool → EventFuseVerdict,
      ∀ ev ds ss cj fj,
        f ds ss cj fj = admitEventPreservingFuse ev (anyShared ds ss) cj fj := by
  rintro ⟨f, hf⟩
  have h1 : f [1, 2] [1, 2] true false = EventFuseVerdict.accepted := by
    rw [hf .symmetricAncillaryContrast [1, 2] [1, 2] true false]
    decide
  have h2 : f [1, 2] [1, 2] true false = EventFuseVerdict.refusedE361CenteredAndCov := by
    rw [hf .asymmetricLocationThreshold [1, 2] [1, 2] true false]
    decide
  rw [h1] at h2
  cases h2

end Sounio.SCSelective
