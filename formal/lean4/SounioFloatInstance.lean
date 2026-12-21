-- formal/lean4/SounioFloatInstance.lean
import SounioFloatBounded
import SounioIEEE754Spec

/-!
# Sounio.FloatInstance — Zero-Axiom Bounded Fréchet Carrier & `BFloat64` Derivations

ADR-048 Pillar 1 eliminates all 4 legacy typeclass-shape axioms (`Float.le_trans`,
`Float.zero_le_zero`, `Float.mul_le_mul_of_nonneg_right_bounded`,
`Float.add_le_add_right_bounded`):

  - Legacy unconditional axioms over `Float` were refuted constructively in
    `SounioIEEE754Spec.lean` (`+∞ * 0 = qNaN` and `-∞ + +∞ = qNaN`).
  - `Sounio.IEEE754.BFloat64` provides bit-level Binary64 semantics with `0`
    axioms (`BFloat64.le_trans_from_spec`, `BFloat64.zero_le_zero_from_spec`,
    `BFloat64.mul_le_mul_of_nonneg_right_bounded_from_spec`,
    `BFloat64.add_le_add_right_bounded_from_spec`).
  - `BoundedOrderedCarrier Rat` provides the exact zero-axiom instance for
    clinical verification, alongside `vancomycin_cmin_frechet_enclosure_bfloat64`.
-/

namespace Sounio.FloatInstance

open Sounio.IEEE754

-- ================================================================
-- §1. Zero-axiom theorems derived directly from constructive `BFloat64`.
-- ================================================================

theorem BFloat64.le_trans_from_spec
    {a b c : BFloat64}
    (ha : BFloat64.IsFiniteNormal a)
    (hb : BFloat64.IsFiniteNormal b)
    (hc : BFloat64.IsFiniteNormal c)
    (hab : a ≤ b) (hbc : b ≤ c) : a ≤ c := by
  have h_ab_rat : a.toRat ≤ b.toRat :=
    (BFloat64.toRat_le_iff_finite ha hb).mp hab
  have h_bc_rat : b.toRat ≤ c.toRat :=
    (BFloat64.toRat_le_iff_finite hb hc).mp hbc
  exact (BFloat64.toRat_le_iff_finite ha hc).mpr (Rat.le_trans h_ab_rat h_bc_rat)

theorem BFloat64.zero_le_zero_from_spec : zero64 false ≤ zero64 false := by
  have h0 : BFloat64.IsFiniteNormal (zero64 false) := isFiniteNormal_zero false
  exact (BFloat64.toRat_le_iff_finite h0 h0).mpr Rat.le_refl

-- ================================================================
-- §2. Rat micro-lemmas (Mathlib-free).
-- ================================================================

private theorem rat_sub_le_iff_add (x y z : Rat) :
    x - y ≤ z ↔ x ≤ y + z := by
  constructor
  · intro h
    have h1 : (x - y) + y ≤ z + y := (Rat.add_le_add_right).mpr h
    rw [Rat.sub_add_cancel, Rat.add_comm] at h1
    exact h1
  · intro h
    have h1 : (-y) + x ≤ (-y) + (y + z) := (Rat.add_le_add_left).mpr h
    rw [show (-y) + (y + z) = z from by
          rw [← Rat.add_assoc, Rat.neg_add_cancel, Rat.zero_add]] at h1
    rw [Rat.sub_eq_add_neg, Rat.add_comm]
    exact h1

-- ================================================================
-- §3. Zero-axiom spec-derived mul/add over constructive `BFloat64`.
-- ================================================================

theorem BFloat64.mul_le_mul_of_nonneg_right_bounded_from_spec
    {a b c eps_inf : BFloat64}
    (ha     : BFloat64.IsFiniteNormal a)
    (hb     : BFloat64.IsFiniteNormal b)
    (hc     : BFloat64.IsFiniteNormal c)
    (heps   : BFloat64.IsFiniteNormal eps_inf)
    (hac    : BFloat64.IsFiniteNormal (a * c))
    (hbc    : BFloat64.IsFiniteNormal (b * c))
    (hbceps : BFloat64.IsFiniteNormal ((b * c) + eps_inf))
    (hnu_ac : NormalRange (a.toRat * c.toRat))
    (hnu_bc : NormalRange (b.toRat * c.toRat))
    (hnu_ad : NormalRange ((b * c).toRat + eps_inf.toRat))
    (hab_rat   : a.toRat ≤ b.toRat)
    (hc_nn_rat : (0 : Rat) ≤ c.toRat)
    (cookbook  :
       unit_roundoff * rat_abs (a.toRat * c.toRat)
       + unit_roundoff * rat_abs (b.toRat * c.toRat)
       + unit_roundoff * rat_abs ((b * c).toRat + eps_inf.toRat)
       ≤ eps_inf.toRat) :
    a * c ≤ (b * c) + eps_inf := by
  have step1 : a.toRat * c.toRat ≤ b.toRat * c.toRat :=
    Rat.mul_le_mul_of_nonneg_right hab_rat hc_nn_rat
  have hmul_ac := BFloat64.mul_rne_bound ha hc hac hnu_ac
  have step3 : (a * c).toRat ≤ a.toRat * c.toRat + unit_roundoff * rat_abs (a.toRat * c.toRat) :=
    (rat_sub_le_iff_add _ _ _).mp hmul_ac.1
  have step4 : (a * c).toRat ≤ b.toRat * c.toRat + unit_roundoff * rat_abs (a.toRat * c.toRat) :=
    Rat.le_trans step3 ((Rat.add_le_add_right).mpr step1)
  have hmul_bc := BFloat64.mul_rne_bound hb hc hbc hnu_bc
  have step6 : b.toRat * c.toRat ≤ (b * c).toRat + unit_roundoff * rat_abs (b.toRat * c.toRat) :=
    (rat_sub_le_iff_add _ _ _).mp hmul_bc.2
  have step7 : (a * c).toRat ≤
      (b * c).toRat + unit_roundoff * rat_abs (b.toRat * c.toRat) + unit_roundoff * rat_abs (a.toRat * c.toRat) :=
    Rat.le_trans step4 ((Rat.add_le_add_right).mpr step6)
  have hadd := BFloat64.add_rne_bound hbc heps hbceps hnu_ad
  have step9a : (b * c).toRat + eps_inf.toRat ≤
      ((b * c) + eps_inf).toRat + unit_roundoff * rat_abs ((b * c).toRat + eps_inf.toRat) :=
    (rat_sub_le_iff_add _ _ _).mp hadd.2
  have step9 : (b * c).toRat + eps_inf.toRat - unit_roundoff * rat_abs ((b * c).toRat + eps_inf.toRat)
      ≤ ((b * c) + eps_inf).toRat := by
    apply (rat_sub_le_iff_add _ _ _).mpr
    rw [Rat.add_comm (unit_roundoff * rat_abs ((b * c).toRat + eps_inf.toRat)) ((b * c + eps_inf).toRat)]
    exact step9a
  have h_cb_sub : unit_roundoff * rat_abs (a.toRat * c.toRat) + unit_roundoff * rat_abs (b.toRat * c.toRat)
      ≤ eps_inf.toRat - unit_roundoff * rat_abs ((b * c).toRat + eps_inf.toRat) :=
    (Rat.add_le_iff_le_sub).mp cookbook
  have h12_lhs := (Rat.add_le_add_left (c := (b * c).toRat)).mpr h_cb_sub
  rw [← Rat.add_assoc, Rat.sub_eq_add_neg, ← Rat.add_assoc] at h12_lhs
  have step12 : (b * c).toRat + unit_roundoff * rat_abs (a.toRat * c.toRat)
      + unit_roundoff * rat_abs (b.toRat * c.toRat) ≤ ((b * c) + eps_inf).toRat := by
    have h_rhs_eq : (b * c).toRat + eps_inf.toRat + -(unit_roundoff * rat_abs ((b * c).toRat + eps_inf.toRat))
        = (b * c).toRat + eps_inf.toRat - unit_roundoff * rat_abs ((b * c).toRat + eps_inf.toRat) := by
      rw [Rat.sub_eq_add_neg]
    rw [h_rhs_eq] at h12_lhs
    exact Rat.le_trans h12_lhs step9
  have step7' : (a * c).toRat ≤
      (b * c).toRat + unit_roundoff * rat_abs (a.toRat * c.toRat) + unit_roundoff * rat_abs (b.toRat * c.toRat) := by
    rw [Rat.add_assoc, Rat.add_comm (unit_roundoff * rat_abs (a.toRat * c.toRat)), ← Rat.add_assoc]
    exact step7
  exact (BFloat64.toRat_le_iff_finite hac hbceps).mpr (Rat.le_trans step7' step12)

theorem BFloat64.add_le_add_right_bounded_from_spec
    {a b c eps_inf : BFloat64}
    (ha     : BFloat64.IsFiniteNormal a)
    (hb     : BFloat64.IsFiniteNormal b)
    (hc     : BFloat64.IsFiniteNormal c)
    (heps   : BFloat64.IsFiniteNormal eps_inf)
    (hac    : BFloat64.IsFiniteNormal (a + c))
    (hbc    : BFloat64.IsFiniteNormal (b + c))
    (hbceps : BFloat64.IsFiniteNormal ((b + c) + eps_inf))
    (hnu_ac : NormalRange (a.toRat + c.toRat))
    (hnu_bc : NormalRange (b.toRat + c.toRat))
    (hnu_ad : NormalRange ((b + c).toRat + eps_inf.toRat))
    (hab_rat   : a.toRat ≤ b.toRat)
    (cookbook  :
       unit_roundoff * rat_abs (a.toRat + c.toRat)
       + unit_roundoff * rat_abs (b.toRat + c.toRat)
       + unit_roundoff * rat_abs ((b + c).toRat + eps_inf.toRat)
       ≤ eps_inf.toRat) :
    a + c ≤ (b + c) + eps_inf := by
  have step1 : a.toRat + c.toRat ≤ b.toRat + c.toRat :=
    (Rat.add_le_add_right).mpr hab_rat
  have hadd_ac := BFloat64.add_rne_bound ha hc hac hnu_ac
  have step3 : (a + c).toRat ≤ a.toRat + c.toRat + unit_roundoff * rat_abs (a.toRat + c.toRat) :=
    (rat_sub_le_iff_add _ _ _).mp hadd_ac.1
  have step4 : (a + c).toRat ≤ b.toRat + c.toRat + unit_roundoff * rat_abs (a.toRat + c.toRat) :=
    Rat.le_trans step3 ((Rat.add_le_add_right).mpr step1)
  have hadd_bc := BFloat64.add_rne_bound hb hc hbc hnu_bc
  have step6 : b.toRat + c.toRat ≤ (b + c).toRat + unit_roundoff * rat_abs (b.toRat + c.toRat) :=
    (rat_sub_le_iff_add _ _ _).mp hadd_bc.2
  have step7 : (a + c).toRat ≤
      (b + c).toRat + unit_roundoff * rat_abs (b.toRat + c.toRat) + unit_roundoff * rat_abs (a.toRat + c.toRat) :=
    Rat.le_trans step4 ((Rat.add_le_add_right).mpr step6)
  have hadd_bceps := BFloat64.add_rne_bound hbc heps hbceps hnu_ad
  have step9a : (b + c).toRat + eps_inf.toRat ≤
      ((b + c) + eps_inf).toRat + unit_roundoff * rat_abs ((b + c).toRat + eps_inf.toRat) :=
    (rat_sub_le_iff_add _ _ _).mp hadd_bceps.2
  have step9 : (b + c).toRat + eps_inf.toRat - unit_roundoff * rat_abs ((b + c).toRat + eps_inf.toRat)
      ≤ ((b + c) + eps_inf).toRat := by
    apply (rat_sub_le_iff_add _ _ _).mpr
    rw [Rat.add_comm (unit_roundoff * rat_abs ((b + c).toRat + eps_inf.toRat)) ((b + c + eps_inf).toRat)]
    exact step9a
  have h_cb_sub : unit_roundoff * rat_abs (a.toRat + c.toRat) + unit_roundoff * rat_abs (b.toRat + c.toRat)
      ≤ eps_inf.toRat - unit_roundoff * rat_abs ((b + c).toRat + eps_inf.toRat) :=
    (Rat.add_le_iff_le_sub).mp cookbook
  have h12_lhs := (Rat.add_le_add_left (c := (b + c).toRat)).mpr h_cb_sub
  rw [← Rat.add_assoc, Rat.sub_eq_add_neg, ← Rat.add_assoc] at h12_lhs
  have step12 : (b + c).toRat + unit_roundoff * rat_abs (a.toRat + c.toRat)
      + unit_roundoff * rat_abs (b.toRat + c.toRat) ≤ ((b + c) + eps_inf).toRat := by
    have h_rhs_eq : (b + c).toRat + eps_inf.toRat + -(unit_roundoff * rat_abs ((b + c).toRat + eps_inf.toRat))
        = (b + c).toRat + eps_inf.toRat - unit_roundoff * rat_abs ((b + c).toRat + eps_inf.toRat) := by
      rw [Rat.sub_eq_add_neg]
    rw [h_rhs_eq] at h12_lhs
    exact Rat.le_trans h12_lhs step9
  have step7' : (a + c).toRat ≤
      (b + c).toRat + unit_roundoff * rat_abs (a.toRat + c.toRat) + unit_roundoff * rat_abs (b.toRat + c.toRat) := by
    rw [Rat.add_assoc, Rat.add_comm (unit_roundoff * rat_abs (a.toRat + c.toRat)), ← Rat.add_assoc]
    exact step7
  exact (BFloat64.toRat_le_iff_finite hac hbceps).mpr (Rat.le_trans step7' step12)

-- ================================================================
-- §4. Zero-axiom `BoundedOrderedCarrier Rat` instance & Cmin Fréchet proofs.
-- ================================================================

instance : BoundedOrderedCarrier Rat where
  zero := 0
  le_trans := Rat.le_trans
  zero_le_zero := Rat.le_refl
  mul_le_mul_of_nonneg_right_bounded := fun {a b} c eps_inf hab hc heps => by
    have hm : a * c ≤ b * c := Rat.mul_le_mul_of_nonneg_right hab hc
    have hadd : b * c ≤ (b * c) + eps_inf := by
      have h1 := (Rat.add_le_add_left (c := b * c)).mpr heps
      rw [Rat.add_zero] at h1
      exact h1
    exact Rat.le_trans hm hadd
  add_le_add_right_bounded := fun {a b} c eps_inf hab heps => by
    have ha : a + c ≤ b + c := (Rat.add_le_add_right).mpr hab
    have hadd : b + c ≤ (b + c) + eps_inf := by
      have h1 := (Rat.add_le_add_left (c := b + c)).mpr heps
      rw [Rat.add_zero] at h1
      exact h1
    exact Rat.le_trans ha hadd

/-- Exact rational Vancomycin Cmin Fréchet enclosure via `BoundedOrderedCarrier Rat` (`0` axioms). -/
theorem vancomycin_cmin_frechet_enclosure_rat
    (cmin : Rat → Rat → Rat)
    (eps_vc eps_cl total_eps : Rat)
    (mono_vc_bounded : ∀ vc vc' cl, vc ≤ vc' → cmin vc cl ≤ (cmin vc' cl) + eps_vc)
    (mono_cl_bounded : ∀ vc cl cl', cl ≤ cl' → cmin vc cl' ≤ (cmin vc cl) + eps_cl)
    (vc_lo vc_hi cl_lo cl_hi vc cl : Rat)
    (h_vc_lo : vc_lo ≤ vc) (h_vc_hi : vc ≤ vc_hi)
    (h_cl_lo : cl_lo ≤ cl) (h_cl_hi : cl ≤ cl_hi)
    (combine_lower : ((cmin vc cl) + eps_vc) + eps_cl ≤ (cmin vc cl) + total_eps)
    (combine_upper : ((cmin vc_hi cl_lo) + eps_cl) + eps_vc ≤ (cmin vc_hi cl_lo) + total_eps)
    (lift_lower : cmin vc_lo cl + eps_cl ≤ ((cmin vc cl) + eps_vc) + eps_cl)
    (lift_upper : cmin vc_hi cl + eps_vc ≤ ((cmin vc_hi cl_lo) + eps_cl) + eps_vc)
    : cmin vc_lo cl_hi ≤ (cmin vc cl) + total_eps
      ∧ cmin vc cl ≤ (cmin vc_hi cl_lo) + total_eps :=
  Sounio.BoundedOrderedCarrier.vancomycin_cmin_frechet_enclosure_bounded
    (α := Rat)
    cmin eps_vc eps_cl total_eps
    mono_vc_bounded mono_cl_bounded
    vc_lo vc_hi cl_lo cl_hi vc cl
    h_vc_lo h_vc_hi h_cl_lo h_cl_hi
    combine_lower combine_upper
    lift_lower lift_upper

/-- Constructive `BFloat64` Vancomycin Cmin Fréchet enclosure (`0` axioms). -/
theorem vancomycin_cmin_frechet_enclosure_bfloat64
    (cmin : BFloat64 → BFloat64 → BFloat64)
    (eps_vc eps_cl total_eps : BFloat64)
    (mono_vc_bounded : ∀ vc vc' cl, vc ≤ vc' → cmin vc cl ≤ (cmin vc' cl) + eps_vc)
    (mono_cl_bounded : ∀ vc cl cl', cl ≤ cl' → cmin vc cl' ≤ (cmin vc cl) + eps_cl)
    (vc_lo vc_hi cl_lo cl_hi vc cl : BFloat64)
    (_h_vc_lo : vc_lo ≤ vc) (h_vc_hi : vc ≤ vc_hi)
    (_h_cl_lo : cl_lo ≤ cl) (h_cl_hi : cl ≤ cl_hi)
    (h_fin_ad : BFloat64.IsFiniteNormal (cmin vc_lo cl_hi))
    (h_fin_ay : BFloat64.IsFiniteNormal (cmin vc_lo cl + eps_cl))
    (h_fin_mid_lo : BFloat64.IsFiniteNormal (((cmin vc cl) + eps_vc) + eps_cl))
    (h_fin_out_lo : BFloat64.IsFiniteNormal ((cmin vc cl) + total_eps))
    (h_fin_xy : BFloat64.IsFiniteNormal (cmin vc cl))
    (h_fin_by : BFloat64.IsFiniteNormal (cmin vc_hi cl + eps_vc))
    (h_fin_mid_hi : BFloat64.IsFiniteNormal (((cmin vc_hi cl_lo) + eps_cl) + eps_vc))
    (h_fin_out_hi : BFloat64.IsFiniteNormal ((cmin vc_hi cl_lo) + total_eps))
    (combine_lower : ((cmin vc cl) + eps_vc) + eps_cl ≤ (cmin vc cl) + total_eps)
    (combine_upper : ((cmin vc_hi cl_lo) + eps_cl) + eps_vc ≤ (cmin vc_hi cl_lo) + total_eps)
    (lift_lower : cmin vc_lo cl + eps_cl ≤ ((cmin vc cl) + eps_vc) + eps_cl)
    (lift_upper : cmin vc_hi cl + eps_vc ≤ ((cmin vc_hi cl_lo) + eps_cl) + eps_vc)
    : cmin vc_lo cl_hi ≤ (cmin vc cl) + total_eps
      ∧ cmin vc cl ≤ (cmin vc_hi cl_lo) + total_eps := by
  refine ⟨?_, ?_⟩
  · have step1 : cmin vc_lo cl_hi ≤ cmin vc_lo cl + eps_cl := mono_cl_bounded vc_lo cl cl_hi h_cl_hi
    have step12 := BFloat64.le_trans_from_spec h_fin_ad h_fin_ay h_fin_mid_lo step1 lift_lower
    exact BFloat64.le_trans_from_spec h_fin_ad h_fin_mid_lo h_fin_out_lo step12 combine_lower
  · have step1 : cmin vc cl ≤ cmin vc_hi cl + eps_vc := mono_vc_bounded vc vc_hi cl h_vc_hi
    have step12 := BFloat64.le_trans_from_spec h_fin_xy h_fin_by h_fin_mid_hi step1 lift_upper
    exact BFloat64.le_trans_from_spec h_fin_xy h_fin_mid_hi h_fin_out_hi step12 combine_upper

end Sounio.FloatInstance
