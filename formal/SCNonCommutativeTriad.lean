import Init.Data.Rat
import Init.Grind.Ordered.Ring

/-!
  SCNonCommutativeTriad.lean — ADR-041 Core CI Mechanization (zero Mathlib, zero `Classical.choice`):
    Pillar `η` (Contextual Moralization & Mediator d-Separation):
      1. `rademacher3_prior_uncorrelated`: 8-state uniform `(-1,+1)^3` law has mean `0`, var `1`, cov `0`.
      2. `rademacher3_chained_colliders_marginals_intact`: under `U1+U2=0 /\ U2+U3=0`, all marginals remain `0` and var `1`.
      3. `rademacher3_chained_colliders_cov13_plus1`: induces `Cov(U1,U3|E) = +1` and `Var(U1-U2|E) = 4 != 2`.
      4. `disconnected_symmetric_filters_preserve_cov0` & `no_flat_mask_separates_chain_from_disconnected`:
         identical flat source footprint `[1,2,3]` admits both `Cov(U1,U3)=+1` (cliques `[1,2],[2,3]`)
         and `Cov(U1,U3)=0` (unary cliques `[1],[2],[3]`).
      5. `stratify_mediator_restores_cov0` & `moralReach_cut_by_mediator`: conditioning on mediator `U2`
         severs the induced moral edge and restores `Cov(U1,U3 | E, U2) = 0`.
    Pillar `θ` (Hierarchical Heterogeneity, Jensen Transport & Mendelian Cantelli Saturation):
      6. `jensen_reciprocal_bias_exceeds_se`: `CL in {1,3}`, `C=12/CL` gives `C(E[CL])=6`, `E[C]=8`, `C_PM=12 > 9`,
         and Jensen gap^2 = 4 > 44 * (9/100); convex curvature transport encloses `8`.
      7. `mendelian_mixture_saturates_cantelli_exact` & `rare_mendelian_gaussian_fails_cantelli_catches`:
         algebraic exactness of Cantelli saturation `sigma2/(sigma2+(c1-mu)^2) = p` and explicit `p=1/200`
         (`4` vs `30`, limit `9`) witness where `mu + 2*sigma < 9` while Cantelli flip `33631/270800 > 1/200`.
    Pillar `ι` (Fixed-Point `release.ptx` Deadzone Autopsy, Dual-Lane `Transcript64` & Backward Quantization Tube):
      8. `pireus_ptx_day4_day5_deadzone_coalescence`: exact integer verification of `release.ptx` Day-4/Day-5
         deadzone (`56*52429` and `54*52429` -> `22`; `-8 + 2*37 = 66 = -10 + 2*38`).
      9. `pireus_q17_scale_eliminates_deadzone` & `reversible_transcript_unique_single_fault`:
         `low <<< 17` separates `21` vs `20`, and step-weighted reversible `Transcript64` separates `(4,+1)` from `(5,+1)`.
     10. `backward_quant_tube_decision_invariance`: certified `L1`-adjoint quantization bound preserves threshold side.

  Strict axiom policy: `#print axioms` subset of `{propext, Quot.sound}` only.
-/

namespace Sounio.SCNonCommutativeTriad

/-! ## 1. Pillar `η`: Chained Colliders, Moral Graph Connectivity & Mediator d-Separation -/

def rad3Outcomes : List (Int × Int × Int) :=
  [ (-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
    ( 1, -1, -1), ( 1, -1, 1), ( 1, 1, -1), ( 1, 1, 1) ]

def mean3_1 (xs : List (Int × Int × Int)) : Rat :=
  ((xs.foldl (fun acc p => acc + p.1) 0 : Int) : Rat) / (xs.length : Rat)

def mean3_2 (xs : List (Int × Int × Int)) : Rat :=
  ((xs.foldl (fun acc p => acc + p.2.1) 0 : Int) : Rat) / (xs.length : Rat)

def mean3_3 (xs : List (Int × Int × Int)) : Rat :=
  ((xs.foldl (fun acc p => acc + p.2.2) 0 : Int) : Rat) / (xs.length : Rat)

def var3_1 (xs : List (Int × Int × Int)) : Rat :=
  let m := mean3_1 xs
  (xs.foldl (fun acc p => acc + ((p.1 : Rat) - m) * ((p.1 : Rat) - m)) 0) / (xs.length : Rat)

def var3_2 (xs : List (Int × Int × Int)) : Rat :=
  let m := mean3_2 xs
  (xs.foldl (fun acc p => acc + ((p.2.1 : Rat) - m) * ((p.2.1 : Rat) - m)) 0) / (xs.length : Rat)

def var3_3 (xs : List (Int × Int × Int)) : Rat :=
  let m := mean3_3 xs
  (xs.foldl (fun acc p => acc + ((p.2.2 : Rat) - m) * ((p.2.2 : Rat) - m)) 0) / (xs.length : Rat)

def cov3_12 (xs : List (Int × Int × Int)) : Rat :=
  let m1 := mean3_1 xs
  let m2 := mean3_2 xs
  (xs.foldl (fun acc p => acc + ((p.1 : Rat) - m1) * ((p.2.1 : Rat) - m2)) 0) / (xs.length : Rat)

def cov3_23 (xs : List (Int × Int × Int)) : Rat :=
  let m2 := mean3_2 xs
  let m3 := mean3_3 xs
  (xs.foldl (fun acc p => acc + ((p.2.1 : Rat) - m2) * ((p.2.2 : Rat) - m3)) 0) / (xs.length : Rat)

def cov3_13 (xs : List (Int × Int × Int)) : Rat :=
  let m1 := mean3_1 xs
  let m3 := mean3_3 xs
  (xs.foldl (fun acc p => acc + ((p.1 : Rat) - m1) * ((p.2.2 : Rat) - m3)) 0) / (xs.length : Rat)

def varDiff3_12 (xs : List (Int × Int × Int)) : Rat :=
  let md := mean3_1 xs - mean3_2 xs
  (xs.foldl (fun acc p =>
    let d : Rat := (p.1 : Rat) - (p.2.1 : Rat) - md
    acc + d * d) 0) / (xs.length : Rat)

def chainColliderPred (p : Int × Int × Int) : Bool :=
  decide (p.1 + p.2.1 == 0) && decide (p.2.1 + p.2.2 == 0)

theorem rademacher3_prior_uncorrelated :
    mean3_1 rad3Outcomes = 0 ∧
    mean3_2 rad3Outcomes = 0 ∧
    mean3_3 rad3Outcomes = 0 ∧
    var3_1 rad3Outcomes = 1 ∧
    var3_2 rad3Outcomes = 1 ∧
    var3_3 rad3Outcomes = 1 ∧
    cov3_12 rad3Outcomes = 0 ∧
    cov3_23 rad3Outcomes = 0 ∧
    cov3_13 rad3Outcomes = 0 := by
  decide +kernel

theorem rademacher3_chained_colliders_marginals_intact :
    let kept := rad3Outcomes.filter chainColliderPred
    kept.length = 2 ∧
    mean3_1 kept = 0 ∧ mean3_2 kept = 0 ∧ mean3_3 kept = 0 ∧
    var3_1 kept = 1 ∧ var3_2 kept = 1 ∧ var3_3 kept = 1 := by
  decide +kernel

theorem rademacher3_chained_colliders_cov13_plus1 :
    let kept := rad3Outcomes.filter chainColliderPred
    cov3_13 kept = 1 ∧
    cov3_12 kept = -1 ∧
    varDiff3_12 kept = 4 ∧
    var3_1 kept + var3_2 kept = 2 := by
  decide +kernel

def vals4 : List Int := [-2, -1, 1, 2]

def u4Outcomes : List (Int × Int × Int) :=
  vals4.foldr (fun a acc =>
    vals4.foldr (fun b acc2 =>
      vals4.foldr (fun c acc3 => (a, b, c) :: acc3) acc2) acc) []

def disconnectedUnaryPred (p : Int × Int × Int) : Bool :=
  decide (p.1 * p.1 == 1) && decide (p.2.1 * p.2.1 == 1) && decide (p.2.2 * p.2.2 == 1)

theorem disconnected_symmetric_filters_preserve_cov0 :
    let kept := u4Outcomes.filter disconnectedUnaryPred
    kept.length = 8 ∧
    mean3_1 kept = 0 ∧
    mean3_3 kept = 0 ∧
    cov3_13 kept = 0 := by
  decide +kernel

def containsNat (xs : List Nat) (x : Nat) : Bool :=
  xs.any (fun y => y == x)

def addUnique (xs : List Nat) (x : Nat) : List Nat :=
  if containsNat xs x then xs else x :: xs

def unionUnique (a b : List Nat) : List Nat :=
  b.foldl addUnique a

def filterOut (cut xs : List Nat) : List Nat :=
  xs.filter (fun x => !containsNat cut x)

def anyIn (a b : List Nat) : Bool :=
  a.any (fun x => containsNat b x)

def cliqueStep (cliques : List (List Nat)) (cut : List Nat) (cur : List Nat) : List Nat :=
  cliques.foldl (fun acc c =>
    let active := filterOut cut c
    if anyIn acc active then unionUnique acc active else acc) cur

def moralClosureFuel : Nat → List (List Nat) → List Nat → List Nat → List Nat
  | 0, _, _, cur => cur
  | n + 1, cliques, cut, cur =>
      moralClosureFuel n cliques cut (cliqueStep cliques cut cur)

def moralCoupled (cliques : List (List Nat)) (cut : List Nat) (s1 s2 : Nat) : Bool :=
  if containsNat cut s1 || containsNat cut s2 then false
  else
    let reach := moralClosureFuel (cliques.length + 2) cliques cut [s1]
    containsNat reach s2

theorem moralReach_cut_by_mediator :
    let chainCliques := [[1, 2], [2, 3]]
    let disconnCliques := [[1], [2], [3]]
    moralCoupled chainCliques [] 1 3 = true ∧
    moralCoupled chainCliques [2] 1 3 = false ∧
    moralCoupled disconnCliques [] 1 3 = false := by
  decide +kernel

theorem no_flat_mask_separates_chain_from_disconnected :
    ¬ ∃ classify : List Nat → Nat → Nat → Bool,
      ∀ cliques cut s1 s2,
        classify (cliques.foldl unionUnique []) s1 s2 = moralCoupled cliques cut s1 s2 := by
  rintro ⟨classify, h⟩
  have h1 : classify ([[1, 2], [2, 3]].foldl unionUnique []) 1 3 = true := by
    rw [h [[1, 2], [2, 3]] [] 1 3]
    decide
  have h2 : classify ([[1], [2], [3]].foldl unionUnique []) 1 3 = false := by
    rw [h [[1], [2], [3]] [] 1 3]
    decide
  have heq : ([[1, 2], [2, 3]].foldl unionUnique []) = ([[1], [2], [3]].foldl unionUnique []) := by
    decide
  rw [heq] at h1
  rw [h1] at h2
  cases h2

theorem stratify_mediator_restores_cov0 :
    let keptPlus := rad3Outcomes.filter (fun p => chainColliderPred p && decide (p.2.1 == 1))
    let keptMinus := rad3Outcomes.filter (fun p => chainColliderPred p && decide (p.2.1 == -1))
    cov3_13 keptPlus = 0 ∧ cov3_13 keptMinus = 0 := by
  decide +kernel

/-! ## 2. Pillar `θ`: Hierarchical Bivariance, Jensen Gap & Mendelian Cantelli Saturation -/

def cantelliFlipBound (mu sigma2 tau : Rat) : Rat :=
  sigma2 / (sigma2 + (tau - mu) * (tau - mu))

theorem jensen_reciprocal_bias_exceeds_se :
    let clPM : Rat := 1
    let clUM : Rat := 3
    let dose : Rat := 12
    let muCL : Rat := (clPM + clUM) / 2
    let omegaHet : Rat := ((clPM - muCL) * (clPM - muCL) + (clUM - muCL) * (clUM - muCL)) / 2
    let cAtMean : Rat := dose / muCL
    let trueMeanC : Rat := (dose / clPM + dose / clUM) / 2
    let seVar100 : Rat := ((0 - dose) / (muCL * muCL)) * ((0 - dose) / (muCL * muCL)) * (omegaHet / 100)
    let jensenGapSq : Rat := (trueMeanC - cAtMean) * (trueMeanC - cAtMean)
    let curvLo : Rat := 24 / (clUM * clUM * clUM)
    let curvHi : Rat := 24 / (clPM * clPM * clPM)
    let jensenEnvLo : Rat := cAtMean + (1 / 2) * curvLo * omegaHet
    let jensenEnvHi : Rat := cAtMean + (1 / 2) * curvHi * omegaHet
    muCL = 2 ∧ omegaHet = 1 ∧ cAtMean = 6 ∧ trueMeanC = 8 ∧
    seVar100 = 9 / 100 ∧ jensenGapSq = 4 ∧
    jensenGapSq > 44 * seVar100 ∧
    jensenEnvLo ≤ trueMeanC ∧ trueMeanC ≤ jensenEnvHi := by
  decide +kernel

private theorem cantelli_binary_denom_identity (p c0 c1 : Rat) :
    let mu := (1 - p) * c0 + p * c1
    let sigma2 := p * (1 - p) * (c1 - c0) * (c1 - c0)
    sigma2 + (c1 - mu) * (c1 - mu) = (1 - p) * ((c1 - c0) * (c1 - c0)) := by
  intro mu sigma2
  dsimp only [mu, sigma2]
  grind

private theorem rat_prod_ne_zero {a b : Rat} (ha : a ≠ 0) (hb : b ≠ 0) : a * b ≠ 0 := by
  intro hab
  have h1 : a⁻¹ * (a * b) = a⁻¹ * 0 := congrArg (a⁻¹ * ·) hab
  rw [← Rat.mul_assoc, Rat.inv_mul_cancel _ ha, Rat.one_mul, Rat.mul_zero] at h1
  exact hb h1

theorem mendelian_mixture_saturates_cantelli_exact
    (p c0 c1 : Rat) (hp1 : 1 - p ≠ 0) (hd : c1 - c0 ≠ 0) :
    let mu := (1 - p) * c0 + p * c1
    let sigma2 := p * (1 - p) * (c1 - c0) * (c1 - c0)
    cantelliFlipBound mu sigma2 c1 = p := by
  intro mu sigma2
  unfold cantelliFlipBound
  have hden := cantelli_binary_denom_identity p c0 c1
  dsimp only [mu, sigma2] at hden ⊢
  rw [hden]
  have hnum : p * (1 - p) * (c1 - c0) * (c1 - c0) =
      p * ((1 - p) * ((c1 - c0) * (c1 - c0))) := by
    grind
  rw [hnum]
  have hnz : (1 - p) * ((c1 - c0) * (c1 - c0)) ≠ 0 :=
    rat_prod_ne_zero hp1 (rat_prod_ne_zero hd hd)
  rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel _ hnz, Rat.mul_one]

theorem rare_mendelian_gaussian_fails_cantelli_catches :
    let p : Rat := 1 / 200
    let c0 : Rat := 4
    let c1 : Rat := 30
    let tau : Rat := 9
    let mu : Rat := (1 - p) * c0 + p * c1
    let sigma2 : Rat := p * (1 - p) * (c1 - c0) * (c1 - c0)
    mu = 413 / 100 ∧
    sigma2 = 33631 / 10000 ∧
    4 * sigma2 < (tau - mu) * (tau - mu) ∧
    cantelliFlipBound mu sigma2 c1 = p ∧
    cantelliFlipBound mu sigma2 tau = 33631 / 270800 ∧
    cantelliFlipBound mu sigma2 tau > p := by
  decide +kernel

/-! ## 3. Pillar `ι`: PTX Deadzone Autopsy, `Transcript64`, & Backward Quantization Tube -/

def absInt (x : Int) : Int :=
  if x >= 0 then x else -x

def qliftRn17 (x : Int) : Int :=
  (absInt x + 65536) / 131072

def shearSigned17 (v c : Int) : Int :=
  let mag := 2 * qliftRn17 (absInt v * c)
  if v >= 0 then mag else -mag

def shearOppSigned17 (v c : Int) : Int :=
  let mag := 2 * qliftRn17 (absInt v * c)
  if v > 0 then -mag else mag

def cubicEvenDay4 (sd0 sd1 : Int) : Int :=
  let m0 := absInt sd0 % 256
  let m1 := absInt sd1 % 256
  let s0 := if sd0 >= 0 then m0 else -m0
  let s1 := if sd1 >= 0 then m1 else -m1
  let prod := s0 * s1
  let mag := 2 * qliftRn17 (absInt prod * 32)
  if prod >= 0 then mag else -mag

def pireusDay4Sd0After (low : Int) : Int × Int × Int × Int × Int :=
  let sd0_in := 56 + 2 * low
  let sd1_in := 82
  let cubic := cubicEvenDay4 sd0_in sd1_in
  let s0_a := sd0_in + shearOppSigned17 sd1_in 32768
  let s1_a := sd1_in + shearSigned17 s0_a 52429
  let s0_b := s0_a + shearOppSigned17 s1_a 32768
  (sd0_in, cubic, s0_a, s1_a, s0_b)

theorem pireus_ptx_day4_day5_deadzone_coalescence :
    let (in21, cub21, a21, s1_21, out21) := pireusDay4Sd0After 21
    let (in20, cub20, a20, s1_20, out20) := pireusDay4Sd0After 20
    in21 = 98 ∧ in20 = 96 ∧
    cub21 = 4 ∧ cub20 = 4 ∧
    a21 = 56 ∧ a20 = 54 ∧
    s1_21 = 126 ∧ s1_20 = 126 ∧
    out21 = -8 ∧ out20 = -10 ∧
    out21 + 2 * 37 = 66 ∧
    out20 + 2 * 38 = 66 := by
  decide +kernel

theorem pireus_q17_scale_eliminates_deadzone :
    let q21 := (21 : Int) * 131072
    let q20 := (20 : Int) * 131072
    qliftRn17 (q21 * 52429) = 1101009 ∧
    qliftRn17 (q20 * 52429) = 1048580 ∧
    qliftRn17 (q21 * 52429) ≠ qliftRn17 (q20 * 52429) := by
  decide +kernel

def transcriptWeight (t : Int) : Int := 2 * t + 3

def transcriptStep (tr t low : Int) : Int :=
  tr + transcriptWeight t * (low * 268435399 + 1)

def transcriptInvStep (tr t low : Int) : Int :=
  tr - transcriptWeight t * (low * 268435399 + 1)

theorem reversible_transcript_bijection (tr t low : Int) :
    transcriptInvStep (transcriptStep tr t low) t low = tr ∧
    transcriptStep (transcriptInvStep tr t low) t low = tr := by
  unfold transcriptStep transcriptInvStep
  omega

theorem reversible_transcript_unique_single_fault
    (t1 t2 d1 d2 : Int) (ht1 : 0 ≤ t1) (ht2 : 0 ≤ t2) (ht : t1 ≠ t2) :
    ¬ (transcriptWeight t1 * (d1 * 268435399) = transcriptWeight t2 * (d2 * 268435399) ∧
       absInt d1 = 1 ∧ absInt d2 = 1) := by
  intro ⟨heq, ha1, ha2⟩
  unfold transcriptWeight at heq
  unfold absInt at ha1 ha2
  have hcase1 : d1 = 1 ∨ d1 = -1 := by omega
  have hcase2 : d2 = 1 ∨ d2 = -1 := by omega
  rcases hcase1 with rfl | rfl <;> rcases hcase2 with rfl | rfl <;> omega

def sumWeightedErr : List (Int × Int) → Int
  | [] => 0
  | (a, r) :: rest => a * r + sumWeightedErr rest

def sumL1Eps (eps : Int) : List (Int × Int) → Int
  | [] => 0
  | (a, _) :: rest => absInt a * eps + sumL1Eps eps rest

private theorem absInt_eq_natAbs (x : Int) : absInt x = (x.natAbs : Int) := by
  unfold absInt
  omega

private theorem absInt_mul (a b : Int) : absInt (a * b) = absInt a * absInt b := by
  rw [absInt_eq_natAbs (a * b), absInt_eq_natAbs a, absInt_eq_natAbs b, Int.natAbs_mul, Int.natCast_mul]

private theorem absInt_add_le (a b : Int) : absInt (a + b) ≤ absInt a + absInt b := by
  unfold absInt
  omega

theorem sumWeightedErr_le_sumL1Eps (eps : Int) (heps : 0 ≤ eps) :
    ∀ steps : List (Int × Int),
      (∀ p, p ∈ steps → absInt p.2 ≤ eps) →
      absInt (sumWeightedErr steps) ≤ sumL1Eps eps steps
  | [], _ => by simp [sumWeightedErr, sumL1Eps, absInt]
  | (a, r) :: rest, hbound => by
      have hr : absInt r ≤ eps := hbound (a, r) (by simp)
      have hrest : absInt (sumWeightedErr rest) ≤ sumL1Eps eps rest :=
        sumWeightedErr_le_sumL1Eps eps heps rest (fun q hq => hbound q (by simp [hq]))
      have ha_nn : 0 ≤ absInt a := by unfold absInt; omega
      have hterm : absInt (a * r) ≤ absInt a * eps := by
        rw [absInt_mul]
        exact Int.mul_le_mul_of_nonneg_left hr ha_nn
      have htr : absInt (a * r + sumWeightedErr rest) ≤ absInt (a * r) + absInt (sumWeightedErr rest) :=
        absInt_add_le (a * r) (sumWeightedErr rest)
      have hsum : absInt (a * r) + absInt (sumWeightedErr rest) ≤ absInt a * eps + sumL1Eps eps rest := by
        omega
      simpa [sumWeightedErr, sumL1Eps] using Int.le_trans htr hsum

theorem backward_quant_tube_decision_invariance
    (S tau eps : Int) (steps : List (Int × Int))
    (heps : 0 ≤ eps)
    (hbound : ∀ p, p ∈ steps → absInt p.2 ≤ eps)
    (hmarg : sumL1Eps eps steps < absInt (S - tau)) :
    (S + sumWeightedErr steps < tau ↔ S < tau) := by
  have herr : absInt (sumWeightedErr steps) ≤ sumL1Eps eps steps :=
    sumWeightedErr_le_sumL1Eps eps heps steps hbound
  have habs_err : absInt (sumWeightedErr steps) < absInt (S - tau) := by omega
  unfold absInt at habs_err
  omega

end Sounio.SCNonCommutativeTriad
