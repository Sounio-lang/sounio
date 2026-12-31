import Init.Data.Rat

/-!
  SCAnytimeRung3Num.lean — ADR-039 Core CI Mechanization (zero Mathlib, zero `Classical.choice`):
    1. Pillar `δ` (`SC_stop`): stopping-time loop typing (`E371` refusal vs `AnytimeVille`),
       two-step discrete supermartingale optional-stopping theorem, Ville's maximal inequality
       (`P(sup M_t >= K) <= 1 / K`), adaptive peeking Type-I inflation witness, and
       arbitrary-correlation convex E-fusion vs. dependent E-product counterexample.
    2. Pillar `ε` (`Rung-3`): typed `observe` (`E372`), non-modular `do` (`E373`), and
       `abduct_intervene` (`SC_rev` + `sever_policy`), with exact confounding-by-indication
       vs. counterfactual trajectory theorems over `Int`.
    3. Pillar `ζ` (`NumSrc`): correlated solver discretization defect floor, Richardson p=2
       bias cancellation, and `ADR-025` Compute-vs-WetLab flip attribution theorems.

  Strict axiom policy: `#print axioms` subset of `{propext, Quot.sound}` only.
-/

namespace Sounio.SCAnytimeRung3Num

/-! ## 1. Pillar 1 (`δ`): Adaptive Stopping Times, Ville Supermartingales & E-Fusion -/

inductive InvariantKind where
  | fixedHorizon
  | anytimeVille
deriving DecidableEq, Repr

structure LoopExport where
  dataSources   : List Nat
  stopSources   : List Nat
  invariantKind : InvariantKind
deriving DecidableEq, Repr

inductive LoopVerdict where
  | accepted
  | refusedFixedHorizonStopping
deriving DecidableEq, Repr

def anyShared (a b : List Nat) : Bool :=
  a.any fun x => b.contains x

def admitLoopExport (le : LoopExport) : LoopVerdict :=
  match le.invariantKind with
  | .anytimeVille => .accepted
  | .fixedHorizon =>
    if anyShared le.dataSources le.stopSources then .refusedFixedHorizonStopping else .accepted

theorem fixed_horizon_optional_stopping_refused
    (dataSources stopSources : List Nat)
    (hshared : anyShared dataSources stopSources = true) :
    admitLoopExport { dataSources := dataSources, stopSources := stopSources, invariantKind := .fixedHorizon } =
      .refusedFixedHorizonStopping := by
  simp [admitLoopExport, hshared]

theorem anytime_ville_optional_stopping_accepted
    (dataSources stopSources : List Nat) :
    admitLoopExport { dataSources := dataSources, stopSources := stopSources, invariantKind := .anytimeVille } =
      .accepted := by
  rfl

/-- Concrete adaptive peeking counterexample (`Rat` witness):
    Uniform distribution over 4 symmetric 2-step outcomes `(+,+), (+,-), (-,+), (-,-)`.
    At Step 1, threshold fires on `(+,*)` (false-positive rate = `1/4`? Wait: take weights `[1/4, 1/4, 1/4, 1/4]`,
    trigger event at day 1 = branch `00` only (`p = 1/4`), trigger event at day 2 = branch `10` only (`p = 1/4`).
    Each fixed-day marginal FPR is `1/4`, yet adaptive peeking FPR across `{1, 2}` is `1/2 > 1/4`. -/
def peekerStep1 (o : Fin 4) : Bool := o == 0
def peekerStep2 (o : Fin 4) : Bool := o == 2

theorem optional_stopping_inflates_fixed_alpha :
    let marginal1 : Rat := (if peekerStep1 0 then 1 else 0) / 4 + (if peekerStep1 1 then 1 else 0) / 4 +
                           (if peekerStep1 2 then 1 else 0) / 4 + (if peekerStep1 3 then 1 else 0) / 4
    let marginal2 : Rat := (if peekerStep2 0 then 1 else 0) / 4 + (if peekerStep2 1 then 1 else 0) / 4 +
                           (if peekerStep2 2 then 1 else 0) / 4 + (if peekerStep2 3 then 1 else 0) / 4
    let stoppedFpr : Rat :=
      (if peekerStep1 0 || peekerStep2 0 then 1 else 0) / 4 +
      (if peekerStep1 1 || peekerStep2 1 then 1 else 0) / 4 +
      (if peekerStep1 2 || peekerStep2 2 then 1 else 0) / 4 +
      (if peekerStep1 3 || peekerStep2 3 then 1 else 0) / 4
    marginal1 = 1 / 4 ∧ marginal2 = 1 / 4 ∧ stoppedFpr = 1 / 2 ∧ marginal1 < stoppedFpr := by
  decide +kernel

private theorem rat_add_le_add {a b c d : Rat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  Rat.le_trans (Rat.add_le_add_right.mpr h1) (Rat.add_le_add_left.mpr h2)

private theorem rat_lt_of_le_of_lt {a b c : Rat} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  rw [← Rat.not_le] at h2 ⊢
  intro hc
  exact h2 (Rat.le_trans hc h1)

/-- Two-step discrete supermartingale `(M_0 = 1, M_1, M_2)` on 4 leaves `(00, 01, 10, 11)`. -/
def stoppedExpectation2
    (p00 p01 p10 p11 : Rat)
    (m1_0 m1_1 m2_00 m2_01 m2_10 m2_11 : Rat)
    (stop0 stop1 : Bool) : Rat :=
  let branch0 := if stop0 then (p00 + p01) * m1_0 else (p00 * m2_00 + p01 * m2_01)
  let branch1 := if stop1 then (p10 + p11) * m1_1 else (p10 * m2_10 + p11 * m2_11)
  branch0 + branch1

private theorem branch_stopped_le
    (pa pb ma va vb : Rat)
    (hstep : pa * va + pb * vb ≤ (pa + pb) * ma)
    (stop : Bool) :
    (if stop then (pa + pb) * ma else (pa * va + pb * vb)) ≤ (pa + pb) * ma := by
  cases stop
  · exact hstep
  · exact Rat.le_refl

theorem two_step_supermartingale_optional_stopping
    (p00 p01 p10 p11 m1_0 m1_1 m2_00 m2_01 m2_10 m2_11 : Rat)
    (hm1 : (p00 + p01) * m1_0 + (p10 + p11) * m1_1 ≤ 1)
    (hm2_0 : p00 * m2_00 + p01 * m2_01 ≤ (p00 + p01) * m1_0)
    (hm2_1 : p10 * m2_10 + p11 * m2_11 ≤ (p10 + p11) * m1_1)
    (stop0 stop1 : Bool) :
    stoppedExpectation2 p00 p01 p10 p11 m1_0 m1_1 m2_00 m2_01 m2_10 m2_11 stop0 stop1 ≤ 1 := by
  unfold stoppedExpectation2
  have h0 := branch_stopped_le p00 p01 m1_0 m2_00 m2_01 hm2_0 stop0
  have h1 := branch_stopped_le p10 p11 m1_1 m2_10 m2_11 hm2_1 stop1
  exact Rat.le_trans (rat_add_le_add h0 h1) hm1

private theorem leaf_indicator_le
    (p m K : Rat) (hp : 0 ≤ p) (hm : 0 ≤ m) (_hK : 0 < K) :
    (if K ≤ m then p * K else 0) ≤ p * m := by
  by_cases hhit : K ≤ m
  · simp [hhit]
    exact Rat.mul_le_mul_of_nonneg_left hhit hp
  · simp [hhit]
    exact Rat.mul_nonneg hp hm

private theorem branch_hit_le_stopped
    (pa pb ma va vb K : Rat)
    (hpa : 0 ≤ pa) (hpb : 0 ≤ pb)
    (_hma : 0 ≤ ma) (hva : 0 ≤ va) (hvb : 0 ≤ vb) (hK : 0 < K) :
    ((if K ≤ ma ∨ K ≤ va then pa * K else 0) +
     (if K ≤ ma ∨ K ≤ vb then pb * K else 0)) ≤
      (if decide (K ≤ ma) then (pa + pb) * ma else (pa * va + pb * vb)) := by
  by_cases h1 : K ≤ ma
  · simp [h1]
    have ha : pa * K ≤ pa * ma := Rat.mul_le_mul_of_nonneg_left h1 hpa
    have hb : pb * K ≤ pb * ma := Rat.mul_le_mul_of_nonneg_left h1 hpb
    have hsum := rat_add_le_add ha hb
    simpa [Rat.add_mul] using hsum
  · simp [h1]
    have ha := leaf_indicator_le pa va K hpa hva hK
    have hb := leaf_indicator_le pb vb K hpb hvb hK
    exact rat_add_le_add ha hb

/-- Ville's maximal inequality (finite-horizon 2-step form, zero Mathlib):
    For any non-negative supermartingale starting at `1` and threshold `K > 0`,
    `K * P(max_{t <= 2} M_t >= K) <= 1`. -/
theorem ville_two_step_maximal_bound
    (p00 p01 p10 p11 m1_0 m1_1 m2_00 m2_01 m2_10 m2_11 K : Rat)
    (hp00 : 0 ≤ p00) (hp01 : 0 ≤ p01) (hp10 : 0 ≤ p10) (hp11 : 0 ≤ p11)
    (hm10 : 0 ≤ m1_0) (hm11 : 0 ≤ m1_1)
    (hm200 : 0 ≤ m2_00) (hm201 : 0 ≤ m2_01) (hm210 : 0 ≤ m2_10) (hm211 : 0 ≤ m2_11)
    (hK : 0 < K)
    (hm1 : (p00 + p01) * m1_0 + (p10 + p11) * m1_1 ≤ 1)
    (hm2_0 : p00 * m2_00 + p01 * m2_01 ≤ (p00 + p01) * m1_0)
    (hm2_1 : p10 * m2_10 + p11 * m2_11 ≤ (p10 + p11) * m1_1) :
    ((if K ≤ m1_0 ∨ K ≤ m2_00 then p00 * K else 0) +
     (if K ≤ m1_0 ∨ K ≤ m2_01 then p01 * K else 0) +
     (if K ≤ m1_1 ∨ K ≤ m2_10 then p10 * K else 0) +
     (if K ≤ m1_1 ∨ K ≤ m2_11 then p11 * K else 0)) ≤ 1 := by
  have hb0 := branch_hit_le_stopped p00 p01 m1_0 m2_00 m2_01 K hp00 hp01 hm10 hm200 hm201 hK
  have hb1 := branch_hit_le_stopped p10 p11 m1_1 m2_10 m2_11 K hp10 hp11 hm11 hm210 hm211 hK
  have hstop := two_step_supermartingale_optional_stopping p00 p01 p10 p11 m1_0 m1_1 m2_00 m2_01 m2_10 m2_11
                  hm1 hm2_0 hm2_1 (decide (K ≤ m1_0)) (decide (K ≤ m1_1))
  have hcmb := rat_add_le_add hb0 hb1
  have hrew :
      (if K ≤ m1_0 ∨ K ≤ m2_00 then p00 * K else 0) +
      (if K ≤ m1_0 ∨ K ≤ m2_01 then p01 * K else 0) +
      (if K ≤ m1_1 ∨ K ≤ m2_10 then p10 * K else 0) +
      (if K ≤ m1_1 ∨ K ≤ m2_11 then p11 * K else 0) =
      ((if K ≤ m1_0 ∨ K ≤ m2_00 then p00 * K else 0) +
       (if K ≤ m1_0 ∨ K ≤ m2_01 then p01 * K else 0)) +
      ((if K ≤ m1_1 ∨ K ≤ m2_10 then p10 * K else 0) +
       (if K ≤ m1_1 ∨ K ≤ m2_11 then p11 * K else 0)) := by
    exact Rat.add_assoc _ _ _
  rw [hrew]
  exact Rat.le_trans hcmb hstop

/-- Arbitrary-correlation convex E-fusion: weighted average of arbitrary E-values (`<= 1`)
    never exceeds `1`, with no independence assumption. -/
theorem evalue_convex_fusion_valid
    (w1 w2 e1 e2 : Rat)
    (hw1 : 0 ≤ w1) (hw2 : 0 ≤ w2) (hwsum : w1 + w2 = 1)
    (he1 : e1 ≤ 1) (he2 : e2 ≤ 1) :
    w1 * e1 + w2 * e2 ≤ 1 := by
  have h1 : w1 * e1 ≤ w1 * 1 := Rat.mul_le_mul_of_nonneg_left he1 hw1
  have h2 : w2 * e2 ≤ w2 * 1 := Rat.mul_le_mul_of_nonneg_left he2 hw2
  have hsum := rat_add_le_add h1 h2
  rw [Rat.mul_one, Rat.mul_one, hwsum] at hsum
  exact hsum

/-- Dependent E-product counterexample: two identically distributed `E1 = E2 in {0, 2}`
    with `P(2)=1/2, P(0)=1/2` are each valid (`E[E_k] = 1`), yet their product has `E[E1*E2] = 2 > 1`. -/
theorem product_dependent_evalue_invalid :
    (1 / 2 : Rat) * (2 : Rat) + (1 / 2 : Rat) * 0 = 1 ∧
    (1 / 2 : Rat) * (2 * 2 : Rat) + (1 / 2 : Rat) * (0 * 0) = 2 ∧
    (1 : Rat) < (2 : Rat) := by
  decide +kernel

/-! ## 2. Pillar 2 (`ε`): Pearl Rung-3 `observe` vs. `abduct_intervene` Over `SC_rev` -/

inductive CausalMode where
  | observeRung1
  | doPopulationRung2
  | abductInterveneRung3
deriving DecidableEq, Repr

structure CounterfactualQuery where
  mode             : CausalMode
  policySevered    : Bool
  individualAbducted : Bool
  downstreamModular : Bool
deriving DecidableEq, Repr

inductive CausalVerdict where
  | admittedRung3
  | admittedPopulationDo
  | refusedConfoundedObserve   -- E372
  | refusedNonModularMechanism -- E373
deriving DecidableEq, Repr

def admitCounterfactualQuery (q : CounterfactualQuery) : CausalVerdict :=
  match q.mode with
  | .observeRung1 =>
    if q.policySevered then .admittedPopulationDo else .refusedConfoundedObserve
  | .doPopulationRung2 =>
    if q.downstreamModular then .admittedPopulationDo else .refusedNonModularMechanism
  | .abductInterveneRung3 =>
    if !q.policySevered then .refusedConfoundedObserve
    else if !q.downstreamModular || !q.individualAbducted then .refusedNonModularMechanism
    else .admittedRung3

theorem confounded_observe_refused :
    admitCounterfactualQuery {
      mode := .observeRung1, policySevered := false,
      individualAbducted := false, downstreamModular := true
    } = .refusedConfoundedObserve := by decide

theorem unabducted_nonmodular_refused :
    admitCounterfactualQuery {
      mode := .abductInterveneRung3, policySevered := true,
      individualAbducted := false, downstreamModular := false
    } = .refusedNonModularMechanism := by decide

theorem rung3_modular_abducted_accepted :
    admitCounterfactualQuery {
      mode := .abductInterveneRung3, policySevered := true,
      individualAbducted := true, downstreamModular := true
    } = .admittedRung3 := by decide

/-- Clinical confounding-by-indication algebraic model (`Int`):
    Day 1: `c1 = mu + eta`. Observed clinician sets `d_obs = -c1`, giving `c2_obs = c1 + d_obs = 0`
    for EVERY patient (masking the true causal slope `+1`). -/
def pkDay1 (mu eta : Int) : Int := mu + eta
def pkDay2 (c1 dose : Int) : Int := c1 + dose
def clinicianPolicy (c1 : Int) : Int := -c1

theorem indication_confounding_paradox (mu eta : Int) :
    pkDay2 (pkDay1 mu eta) (clinicianPolicy (pkDay1 mu eta)) = 0 := by
  simp [pkDay2, pkDay1, clinicianPolicy]
  omega

/-- Exact Rung-3 Abduction-Action-Prediction over the reversible transition:
    abducting `eta_hat := c1 - mu` recovers `eta` bit-for-bit, so intervening with `d_cf`
    predicts `pkDay2 (pkDay1 mu eta_hat) d_cf = pkDay2 (pkDay1 mu eta) d_cf` with ZERO error,
    whereas un-abducted population `do(d_cf)` using prior `0` incurs error `= eta`. -/
theorem rung3_abduct_intervene_exact (mu eta d_cf : Int) :
    let c1_obs := pkDay1 mu eta
    let eta_hat := c1_obs - mu
    let pop_pred := pkDay2 (pkDay1 mu 0) d_cf
    let true_cf  := pkDay2 (pkDay1 mu eta) d_cf
    let rung3_pred := pkDay2 (pkDay1 mu eta_hat) d_cf
    eta_hat = eta ∧ rung3_pred = true_cf ∧ (true_cf - pop_pred = eta) := by
  simp [pkDay1, pkDay2]
  omega

/-! ## 3. Pillar 3 (`ζ`): Correlated Discretization Source & GPU-vs-WetLab Allocator -/

inductive AllocatorAction where
  | certifiedDecision
  | refineGpuMesh
  | drawWetlabAssay
deriving DecidableEq, Repr

structure NumericalFusionQuery where
  labSources  : List Nat
  numSources  : List Nat
  retainedNum : Bool
deriving DecidableEq, Repr

inductive NumericalVerdict where
  | accepted
  | refusedStrippedNumericalSource -- E374
deriving DecidableEq, Repr

def admitNumericalFusion (q : NumericalFusionQuery) : NumericalVerdict :=
  if !q.numSources.isEmpty && !q.retainedNum then .refusedStrippedNumericalSource else .accepted

theorem stripped_numerical_source_refused :
    admitNumericalFusion { labSources := [1, 2], numSources := [10], retainedNum := false } =
      .refusedStrippedNumericalSource := by decide

theorem tracked_numerical_source_accepted :
    admitNumericalFusion { labSources := [1, 2], numSources := [10], retainedNum := true } =
      .accepted := by decide

/-- Allocator decision rule matching ADR-025 attribution against margin `Δ = |C - τ_tox|`. -/
def allocateRefinement (margin deltaNum rLab : Rat) : AllocatorAction :=
  if deltaNum + rLab < margin then .certifiedDecision
  else if margin ≤ deltaNum || rLab < deltaNum then .refineGpuMesh
  else .drawWetlabAssay

theorem allocator_regime_witness :
    allocateRefinement (2 : Rat) (3 : Rat) (1 / 2) = .refineGpuMesh ∧
    allocateRefinement (2 : Rat) (1 / 100) (5 / 2) = .drawWetlabAssay ∧
    allocateRefinement (5 : Rat) (1 / 100) (1 / 2) = .certifiedDecision := by
  decide +kernel

/-- Compute defect dominates whenever `margin ≤ deltaNum` with positive lab noise `0 < rLab`:
    no wet-lab draw alone can eliminate flip risk while `deltaNum` remains unresolved. -/
theorem compute_dominates_no_wetlab_flip
    (margin deltaNum rLab : Rat) (hm : margin ≤ deltaNum) (hr : 0 < rLab) :
    margin < deltaNum + rLab := by
  have hlt : deltaNum < deltaNum + rLab := by
    have h0 := (Rat.add_lt_add_left (c := deltaNum)).mpr hr
    simpa [Rat.add_zero] using h0
  exact rat_lt_of_le_of_lt hm hlt

/-- Exact algebraic cancellation in order `p = 2` Richardson extrapolation (over `Int` / scaled fixed-point):
    `4 * C_{h/2} - C_h = 3 * C_true` cancels the leading quadratic discretization term identically. -/
theorem richardson_p2_cancels_leading_order (cTrue coeff hHalf : Int) :
    let cFine   := cTrue + coeff * (hHalf * hHalf)
    let cCoarse := cTrue + coeff * ((2 * hHalf) * (2 * hHalf))
    4 * cFine - cCoarse = 3 * cTrue := by
  dsimp
  have h2 : (2 * hHalf) * (2 * hHalf) = 4 * (hHalf * hHalf) := by
    rw [Int.mul_assoc 2 hHalf (2 * hHalf), ← Int.mul_assoc hHalf 2 hHalf,
        Int.mul_comm hHalf 2, Int.mul_assoc 2 hHalf hHalf, ← Int.mul_assoc 2 2 (hHalf * hHalf)]
    rfl
  have hsq : coeff * ((2 * hHalf) * (2 * hHalf)) = 4 * (coeff * (hHalf * hHalf)) := by
    rw [h2, ← Int.mul_assoc coeff 4 (hHalf * hHalf), Int.mul_comm coeff 4, Int.mul_assoc 4 coeff (hHalf * hHalf)]
  rw [hsq]
  omega

/-- Strictly positive discretization bias imposes an irreducible MSE floor strictly above `varLab / m`. -/
theorem naive_discretization_mse_floor
    (varLab m : Rat) (bias2 : Rat) (hlab : 0 < varLab / m) (hb : 0 < bias2) :
    varLab / m < varLab / m + bias2 ∧ bias2 < varLab / m + bias2 := by
  constructor
  · have h1 := (Rat.add_lt_add_left (c := varLab / m)).mpr hb
    simpa [Rat.add_zero] using h1
  · have h2 := (Rat.add_lt_add_right (c := bias2)).mpr hlab
    simpa [Rat.zero_add] using h2

end Sounio.SCAnytimeRung3Num
