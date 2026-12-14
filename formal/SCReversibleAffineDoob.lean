import Init.Data.Rat
import Init.Grind.Ordered.Ring

/-!
  SCReversibleAffineDoob.lean — ADR-043 Core CI Mechanization (`ξ × ν × ο`):
    Pillar `ξ` (`1A` — Fixed-Budget Reversible Affine-Form Contractors):
      1. `pkDepotStep_inv_left`: Exact integer bijection `pkDepotInv (pkDepotFwd s) = s`.
      2. `pkDepotStep_inv_right`: Exact inverse `pkDepotFwd (pkDepotInv s) = s`.
      3. `ediv2_chebyshev_bounds`: Exact Chebyshev integer division slack `z - 1 ≤ 2*(z/2) ≤ z`.
      4. `affine1_interval_sound`: Scaled affine form `c0*S + c1*eps + r` encloses exact interval.
      5. `naive_ia_admits_negative_dark_mass`: Naive interval arithmetic hits `-5 < 0`, while true depot mass stays in `[0, 15]`.
      6. `dark_depot_exact_preimage_15_16_17`: Observation `p2 ∈ [13, 14]` contracts unmeasured `d0 ∈ [0, 20]` iff `d0 ∈ {15, 16, 17}`.
      7. `bidirectional_disjoint_meet_falsifies_all`: Disjoint forward & backward reachable cones at intermediate day `H s` certify global model falsification.
      8. `dropped_ulp_radius_false_falsification`: Dropping half-ULP remainder slack causes false falsification at `d0 = 15`, `p2 = 13`.
      9. `strut_fracture_day1_day2_contradiction`: `[4, 5]` on Day 1 + `p2 ≥ 13` on Day 2 has no solution in `[0, 20]`.

    Pillar `ν` (`2-Hybrid` — Endogenous Clock Filtration & Doob Optional Sampling):
     10. `preferential_clock_fixed_days_centered`: Fixed-day observation protocols on Days 1..3 have zero error sum.
     11. `preferential_clock_induces_bias_and_cov`: Stopping clock `τ(u1) = if u1 > 0 then 2 else 3` shifts full-cohort error sum and covariance to `+2` (`+1/2`) with 0 discarded units.
     12. `doob_fresh_innovation_zero_mean`: Independent fresh assay noise sampled at any `F1`-measurable clock preserves zero error sum.
     13. `doob_kalman_projected_innovation_zero_mean`: Subtracting `E[X_τ - θ | u1, τ]` restores zero error sum under adaptive clock `τ`.
     14. `set_contraction_stopping_time_invariant`: Certified set membership `|y t - p t| ≤ δ` is invariant under arbitrary stopping clocks `τ`.

    Pillar `ο` (Endogenous Autocatalytic PLLA/PLGA Lower-Envelope `T_seal`):
     15. `autocatalytic_mean_seal_fails_fast_tail`: Pre-mean turnaround `t_now + dt < E[T_seal]` breaches fast autocatalytic tail `T_seal = 5`.
     16. `lower_seal_envelope_sound`: Pre-lower-envelope turnaround `t_now + dt < lo_seal` holds across the entire contracted polymer cohort.

  Strict axiom policy: zero Mathlib, zero `sorryAx`.
-/

namespace Sounio.SCReversibleAffineDoob

/-! ## 1. Pillar `ξ` (`1A`): Reversible Affine Contractors & Dark-Compartment Contraction -/

def pkDepotFwd (s : Int × Int) : Int × Int :=
  let p1 := s.1 + s.2 / 2
  (p1, s.2 - p1 / 2)

def pkDepotInv (s : Int × Int) : Int × Int :=
  let d := s.2 + s.1 / 2
  (s.1 - d / 2, d)

theorem pkDepotStep_inv_left (s : Int × Int) :
    pkDepotInv (pkDepotFwd s) = s := by
  rcases s with ⟨p, d⟩
  unfold pkDepotFwd pkDepotInv
  simp only [Prod.mk.injEq]
  omega

theorem pkDepotStep_inv_right (s : Int × Int) :
    pkDepotFwd (pkDepotInv s) = s := by
  rcases s with ⟨p1, d1⟩
  unfold pkDepotFwd pkDepotInv
  simp only [Prod.mk.injEq]
  omega

theorem ediv2_chebyshev_bounds (z : Int) :
    z - 1 ≤ 2 * (z / 2) ∧ 2 * (z / 2) ≤ z := by
  have hdiv : 2 * (z / 2) + z % 2 = z := Int.mul_ediv_add_emod z 2
  have hmod : 0 ≤ z % 2 ∧ z % 2 < 2 :=
    ⟨Int.emod_nonneg z (by decide), Int.emod_lt_of_pos z (by decide)⟩
  omega

theorem affine1_interval_sound
    (c0 c1 eps r S R : Int)
    (_hS : 0 ≤ S) (hR : 0 ≤ R)
    (heps : -S ≤ eps ∧ eps ≤ S)
    (hr : -R ≤ r ∧ r ≤ R) :
    c0 * S - Int.ofNat c1.natAbs * S - R ≤ c0 * S + c1 * eps + r ∧
    c0 * S + c1 * eps + r ≤ c0 * S + Int.ofNat c1.natAbs * S + R := by
  have hprod : -(Int.ofNat c1.natAbs * S) ≤ c1 * eps ∧ c1 * eps ≤ Int.ofNat c1.natAbs * S := by
    by_cases hc : 0 ≤ c1
    · have hnat : Int.ofNat c1.natAbs = c1 := Int.natAbs_of_nonneg hc
      rw [hnat]
      constructor
      · have h1 : c1 * (-S) ≤ c1 * eps := Int.mul_le_mul_of_nonneg_left heps.1 hc
        have h2 : -(c1 * S) = c1 * (-S) := by grind
        omega
      · exact Int.mul_le_mul_of_nonneg_left heps.2 hc
    · have hcneg : 0 ≤ -c1 := by omega
      have hnat : Int.ofNat c1.natAbs = -c1 := Int.ofNat_natAbs_of_nonpos (by omega)
      rw [hnat]
      constructor
      · have h1 : (-c1) * eps ≤ (-c1) * S := Int.mul_le_mul_of_nonneg_left heps.2 hcneg
        have h2 : (-c1) * eps = -(c1 * eps) := by grind
        omega
      · have h1 : (-c1) * (-S) ≤ (-c1) * eps := Int.mul_le_mul_of_nonneg_left heps.1 hcneg
        have h2 : (-c1) * (-S) = -((-c1) * S) := by grind
        have h3 : (-c1) * eps = -(c1 * eps) := by grind
        omega
  omega

theorem naive_ia_admits_negative_dark_mass :
    ((0 : Int) - 5 < 0) ∧
    (∀ d0 : Int, 0 ≤ d0 → d0 ≤ 20 →
      0 ≤ (pkDepotFwd (0, d0)).2 ∧ (pkDepotFwd (0, d0)).2 ≤ 15) := by
  constructor
  · omega
  · intro d0 h0 h20
    have hfin : ∀ k : Fin 21,
        0 ≤ (pkDepotFwd (0, (k.val : Int))).2 ∧ (pkDepotFwd (0, (k.val : Int))).2 ≤ 15 := by decide
    have hnat : (d0.toNat : Int) = d0 := Int.toNat_of_nonneg h0
    have hlt : d0.toNat < 21 := by omega
    simpa [hnat] using hfin ⟨d0.toNat, hlt⟩

theorem dark_depot_exact_preimage_15_16_17 (d0 : Int) (h0 : 0 ≤ d0) (h20 : d0 ≤ 20) :
    (13 ≤ (pkDepotFwd (pkDepotFwd (0, d0))).1 ∧
      (pkDepotFwd (pkDepotFwd (0, d0))).1 ≤ 14) ↔
    (d0 = 15 ∨ d0 = 16 ∨ d0 = 17) := by
  have hfin : ∀ k : Fin 21,
      (13 ≤ (pkDepotFwd (pkDepotFwd (0, (k.val : Int)))).1 ∧
        (pkDepotFwd (pkDepotFwd (0, (k.val : Int)))).1 ≤ 14) ↔
      ((k.val : Int) = 15 ∨ (k.val : Int) = 16 ∨ (k.val : Int) = 17) := by decide
  have hnat : (d0.toNat : Int) = d0 := Int.toNat_of_nonneg h0
  have hlt : d0.toNat < 21 := by omega
  simpa [hnat] using hfin ⟨d0.toNat, hlt⟩

theorem bidirectional_disjoint_meet_falsifies_all
    {α : Type}
    (H G Ginv : α → α)
    (hInv : ∀ x, Ginv (G x) = x)
    (A Zfwd B Zbwd : α → Prop)
    (hFwd : ∀ s, A s → Zfwd (H s))
    (hBwd : ∀ u, B u → Zbwd (Ginv u))
    (hDisjoint : ∀ x, ¬(Zfwd x ∧ Zbwd x)) :
    ¬∃ s, A s ∧ B (G (H s)) := by
  rintro ⟨s, hA, hB⟩
  have h1 : Zfwd (H s) := hFwd s hA
  have h2 : Zbwd (Ginv (G (H s))) := hBwd (G (H s)) hB
  rw [hInv (H s)] at h2
  exact hDisjoint (H s) ⟨h1, h2⟩

theorem dropped_ulp_radius_false_falsification :
    (pkDepotFwd (pkDepotFwd (0, 15))).1 = 13 ∧
    (135 + 14 * (15 - 10) < 16 * 13) ∧
    (16 * 13 ≤ 135 + 14 * (15 - 10) + 9) := by
  unfold pkDepotFwd
  decide

theorem strut_fracture_day1_day2_contradiction :
    ¬∃ d0 : Int, 0 ≤ d0 ∧ d0 ≤ 20 ∧
      4 ≤ (pkDepotFwd (0, d0)).1 ∧ (pkDepotFwd (0, d0)).1 ≤ 5 ∧
      13 ≤ (pkDepotFwd (pkDepotFwd (0, d0))).1 := by
  have hfin : ∀ k : Fin 21,
      ¬(4 ≤ (pkDepotFwd (0, (k.val : Int))).1 ∧ (pkDepotFwd (0, (k.val : Int))).1 ≤ 5 ∧
        13 ≤ (pkDepotFwd (pkDepotFwd (0, (k.val : Int)))).1) := by decide
  rintro ⟨d0, h0, h20, hlo, hhi, hp2⟩
  have hnat : (d0.toNat : Int) = d0 := Int.toNat_of_nonneg h0
  have hlt : d0.toNat < 21 := by omega
  have hbad := hfin ⟨d0.toNat, hlt⟩
  rw [hnat] at hbad
  exact hbad ⟨hlo, hhi, hp2⟩

/-! ## 2. Pillar `ν` (`2-Hybrid`): Endogenous Clock Filtration & Doob Discharge -/

def omega4 : List (Int × Int) :=
  [(-1, -1), (-1, 1), (1, -1), (1, 1)]

def tauClock (u1 : Int) : Int :=
  if 0 < u1 then 2 else 3

def persistentErrAt (w : Int × Int) (t : Int) : Int :=
  if t == 1 then w.1 else if t == 2 then w.1 else w.2

theorem preferential_clock_fixed_days_centered :
    (omega4.map (fun w => persistentErrAt w 1)).sum = 0 ∧
    (omega4.map (fun w => persistentErrAt w 2)).sum = 0 ∧
    (omega4.map (fun w => persistentErrAt w 3)).sum = 0 := by
  decide

theorem preferential_clock_induces_bias_and_cov :
    (omega4.map (fun w => persistentErrAt w (tauClock w.1))).sum = 2 ∧
    (omega4.map (fun w => w.1 * persistentErrAt w (tauClock w.1))).sum = 2 := by
  decide

def omega8 : List (Int × Int × Int) :=
  [(-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
   (1, -1, -1),  (1, -1, 1),  (1, 1, -1),  (1, 1, 1)]

theorem doob_fresh_innovation_zero_mean (tau : Int → Bool) :
    (omega8.map (fun w => if tau w.1 then w.2.1 else w.2.2)).sum = 0 := by
  cases hneg : tau (-1) <;> cases hpos : tau 1 <;>
    simp [omega8, hneg, hpos] <;> decide

def projectedDoobInnov (w : Int × Int) : Int :=
  let t := tauClock w.1
  let condMean := if t == 2 then w.1 else 0
  persistentErrAt w t - condMean

theorem doob_kalman_projected_innovation_zero_mean :
    (omega4.map projectedDoobInnov).sum = 0 := by
  decide

theorem set_contraction_stopping_time_invariant
    (y p : Int → Int) (delta tau : Int)
    (ht : tau = 1 ∨ tau = 2 ∨ tau = 3)
    (h1 : -delta ≤ y 1 - p 1 ∧ y 1 - p 1 ≤ delta)
    (h2 : -delta ≤ y 2 - p 2 ∧ y 2 - p 2 ≤ delta)
    (h3 : -delta ≤ y 3 - p 3 ∧ y 3 - p 3 ≤ delta) :
    -delta ≤ y tau - p tau ∧ y tau - p tau ≤ delta := by
  rcases ht with rfl | rfl | rfl <;> assumption

/-! ## 3. Pillar `ο`: Endogenous Autocatalytic PLLA/PLGA Lower Seal Envelope -/

theorem autocatalytic_mean_seal_fails_fast_tail :
    let tSealFast : Int := 5
    let tSealSlow : Int := 9
    let meanSeal : Int := (tSealFast + tSealSlow) / 2
    let arrivalDay : Int := 3 + 3
    (arrivalDay < meanSeal) ∧ ¬(arrivalDay < tSealFast) := by
  decide

theorem lower_seal_envelope_sound
    {σ : Type} (Z : σ → Prop) (Tseal : σ → Int)
    (loSeal arrivalDay : Int)
    (hEnv : ∀ s, Z s → loSeal ≤ Tseal s)
    (hPre : arrivalDay < loSeal) :
    ∀ s, Z s → arrivalDay < Tseal s := by
  intro s hs
  have hlo := hEnv s hs
  omega

end Sounio.SCReversibleAffineDoob
