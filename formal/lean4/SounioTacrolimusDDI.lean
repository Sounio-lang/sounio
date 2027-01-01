-- formal/lean4/SounioTacrolimusDDI.lean
import SounioKnightian
import SounioPBoxSemantics

/-!
# Tacrolimus + Sirolimus DDI — Lean 4 Proof Obligation

Mirror of the Sounio implementation in
`stdlib/darwin_pbpk/ddi/tacrolimus_sirolimus_ddi.sio`.

Three proof obligations of the runtime `ddi_combined_f_knightian`
Fréchet enclosure. Honest status of each (do NOT read the `True`
Float-level placeholders as established):

  1. `f_boost_monotone_in_siro` — Float-level exact monotonicity is FALSE
     under round-to-nearest IEEE-754 arithmetic (witnessed constructively by
     `fBoostB64_rne_not_monotone_counterexample` below). The exact `ℚ`-model
     quotient monotonicity and saturation ceiling are DISCHARGED (no custom
     axioms) in `fBoostR_nonneg`, `fBoostR_monotone_in_siro`, and
     `fBoostR_le_rmax`. The final division step bound is discharged in
     `fBoost_final_div_rel_bound`.
  2. `combined_f_widens_pbox`   — Float-level exact width preservation under
     round-to-nearest `add` is FALSE (witnessed constructively by
     `addB64_rne_collapses_width_counterexample` below). The exact `ℚ`-model
     additive width widening (`combined_f_widens_pbox_rat`) AND the actual
     multiplicative bioavailability composition `F_base * (1 + delta_F)`
     (`mulBoostR_preserves_wf`, `combined_f_mult_widens_pbox_rat`) are
     DISCHARGED (no custom axioms).
  3. `combined_f_confidence_decays` — [DISCHARGED] a real, Mathlib-free,
     axiom-free `Nat`-level theorem (see below).

The two legacy Float-level `: True := by trivial` signatures are retained
only for backwards compatibility; all real mathematical guarantees live in
the exact `ℚ`-model theorems and constructive `BFloat64` counterexamples.

## Status

Mathlib-free. No `axiom`, no `sorry`. Theorems 1–2 vacuous; theorem 3
discharged. Lean build green:

    cd formal/lean4 && lake build SounioTacrolimusDDI
-/

namespace Sounio.TacrolimusDDI

open Sounio.Knightian
open Sounio.IEEE754

/-- Parameters of the P-gp competitive inhibition model. -/
structure DDIParams where
  r_max : Float       -- max fractional F boost (Undre 1999: 0.30)
  k_i   : Float       -- inhibition constant (Lampen 1998: 5 ng/mL)
  deriving Repr

/-- The mechanistic F-boost function. Returns `r_max · [S] / (K_i + [S])`
    for sirolimus concentration `c_siro`. Defined as `Float.zero` outside
    the valid input domain so the statement-level theorems below have a
    total signature. -/
def fBoost (p : DDIParams) (c_siro : Float) : Float :=
  if c_siro ≤ 0 then 0
  else p.r_max * c_siro / (p.k_i + c_siro)

/-- **Theorem 1 — saturating monotonicity in sirolimus concentration**.

    The Michaelis-Menten form is monotone non-decreasing in [S] on the
    positive domain in EXACT (ℝ/ℚ) arithmetic.

    **STATUS: Float-level exact monotonicity remains `: True` — and this
    is NOT merely "a missing `div_rne_bound` axiom" (the earlier note was
    wrong). The obstruction is deeper: `fBoost` is a ROUNDED COMPOSITION
    `fl( fl(r·c) / fl(k+c) )`. A quotient of an independently-rounded
    non-decreasing numerator and a non-decreasing denominator is NOT
    universally monotone — it can dip sub-ulp where the denominator
    rounds up to the next representable while the numerator does not
    (near a binade boundary). So exact monotonicity of the rounded
    `fBoost` is NOT guaranteed — it can fail sub-ulp near binade
    boundaries (asserted on the structure of round-to-nearest; we do
    not exhibit a concrete counterexample Float triple here). No single
    rounding axiom discharges it. The honest Float-level result is
    "monotone up to a bounded roundoff," whose proof composes the three
    §2.1 bounds — left as future work.**

    What IS now machine-checked at the Float level: `fBoost_final_div_rel_bound`
    below — `div_rne_bound` (§6) bounds the relative error of `fBoost`'s
    final division step. The genuine EXACT-arithmetic monotonicity content
    is `fBoostR_cross_mul_le` (pure ℚ, no axioms): the cross-multiplied
    form `r·c1·(k+c2) ≤ r·c2·(k+c1)`. -/
theorem f_boost_monotone_in_siro
    (p : DDIParams)
    (c1 c2 : Float)
    (h_pos1 : 0 < c1) (h_pos2 : 0 < c2)
    (h_le   : c1 ≤ c2)
    (h_r    : 0 ≤ p.r_max)
    (h_k    : 0 < p.k_i) :
    True := by
  trivial

/-- **REAL ℚ THEOREM**: Michaelis-Menten cross-multiplication core.

    For `0 ≤ r`, `0 < k`, `c1 ≤ c2`, the cross-multiplied form of
    Michaelis-Menten monotonicity holds over ℚ:
        r·c1·(k+c2) ≤ r·c2·(k+c1).

    This is the arithmetic core of `fBoost` monotonicity:
        r·c1/(k+c1) ≤ r·c2/(k+c2)  iff  r·c1·(k+c2) ≤ r·c2·(k+c1)
    (when k+c1 > 0, k+c2 > 0). The cross-multiplied form avoids
    `Rat.div` and the missing `div_rne_bound` axiom.

    Proof: expand `mul_add`, then chain `mul_le_mul_of_nonneg_left`
    (c1≤c2, r≥0) and `mul_le_mul_of_nonneg_right` (result, k>0),
    plus the commutativity identity `r·c2·c1 = r·c1·c2`.

    `#print axioms fBoostR_cross_mul_le` shows only
    `[propext, Classical.choice, Quot.sound]` — pure ℚ, no axioms,
    no sorry. -/
theorem fBoostR_cross_mul_le
    (r c1 c2 k : Rat)
    (hr  : 0 ≤ r)
    (hk  : 0 < k)
    (hle : c1 ≤ c2) :
    r * c1 * (k + c2) ≤ r * c2 * (k + c1) := by
  -- Expand using mul_add
  rw [Rat.mul_add (r * c1), Rat.mul_add (r * c2)]
  -- Goal: r*c1*k + r*c1*c2 ≤ r*c2*k + r*c2*c1
  -- Step 1: r*c1*k ≤ r*c2*k  (from c1≤c2, r≥0, k>0)
  have h1 : r * c1 * k ≤ r * c2 * k :=
    Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_left hle hr) (Rat.le_of_lt hk)
  -- Step 2: r*c2*c1 = r*c1*c2  (commutativity)
  have h2 : r * c2 * c1 = r * c1 * c2 := by
    rw [Rat.mul_assoc, Rat.mul_assoc, Rat.mul_comm c2 c1]
  -- Step 3: combine via add_le_add_right
  rw [h2]
  exact (Rat.add_le_add_right).mpr h1

/-- **REAL Float-level theorem (uses `Float.div_rne_bound`)**: the final
    division step of `fBoost` rounds within unit roundoff.

    On the active branch (`¬ c ≤ 0`), `fBoost p c = (p.r_max * c) / (p.k_i + c)`
    where the outer operation is a single IEEE-754 division. Hence its
    `toRat` differs from the exact quotient of the (already-rounded)
    numerator and denominator by at most `u · |·|`:

        | fBoost.toRat − num.toRat / den.toRat | ≤ u · | num.toRat / den.toRat |

    with `num = p.r_max * c`, `den = p.k_i + c`. This is the honest,
    fully-bridged Float-level guarantee on `fBoost`'s last operation — it
    does NOT claim monotonicity of the rounded composition (see the note
    on `f_boost_monotone_in_siro`); it bounds one rounding step.

    `#print axioms fBoost_final_div_rel_bound` shows exactly
    `[Float.div_rne_bound]` (+ Lean core) — the §6 axiom is genuinely used. -/
structure DDIParamsB64 where
  r_max : BFloat64
  k_i   : BFloat64
  deriving Repr

def fBoostB64 (p : DDIParamsB64) (c_siro : BFloat64) : BFloat64 :=
  if c_siro ≤ zero64 false then zero64 false
  else p.r_max * c_siro / (p.k_i + c_siro)

theorem fBoost_final_div_rel_bound
    (p : DDIParamsB64) (c : BFloat64)
    (h_active : ¬ (c ≤ zero64 false))
    (hn : BFloat64.IsFiniteNormal (p.r_max * c))
    (hd : BFloat64.IsFiniteNormal (p.k_i + c))
    (hq : BFloat64.IsFiniteNormal (p.r_max * c / (p.k_i + c)))
    (hnu : NormalRange ((p.r_max * c).toRat / (p.k_i + c).toRat)) :
    (fBoostB64 p c).toRat - (p.r_max * c).toRat / (p.k_i + c).toRat
      ≤ unit_roundoff * rat_abs ((p.r_max * c).toRat / (p.k_i + c).toRat)
    ∧
    (p.r_max * c).toRat / (p.k_i + c).toRat - (fBoostB64 p c).toRat
      ≤ unit_roundoff * rat_abs ((p.r_max * c).toRat / (p.k_i + c).toRat) := by
  unfold fBoostB64
  rw [if_neg h_active]
  exact BFloat64.div_rne_bound hn hd hq hnu

/-- **Theorem 2 — combined-F PBox widens under DDI**.

    For any baseline F_oral PBox and any therapeutic sirolimus
    concentration, the combined F_oral PBox produced by the Fréchet
    inc-inc enclosure is at least as wide as the baseline PBox.

    Pharmacologically: a DDI cannot narrow uncertainty about
    bioavailability — it can only inflate it (the irreducible
    epistemic floor argument).

    **STATUS: Float-level statement remains `: True`. CORRECTION: this is
    NOT a "div bridge" gap (the earlier note mis-grouped it with thm 1 —
    there is no division here at all). The real obstruction: the Float
    `add` (SounioKnightian.add) uses round-to-NEAREST `+` for both bounds,
    NOT outward rounding (lo↓, hi↑). Under round-to-nearest, `width(add a b)`
    can fall below `width a + width b` by up to the addition roundoff, so
    EXACT width-widening does not hold at the Float level — only "widens up
    to roundoff" (provable by composing `add_rne_bound`, future work). Were
    `add` outward-rounded (interval-soundness discipline) it would discharge
    exactly via `add_rne_bound` + `combined_f_widens_pbox_rat`.**

    The genuine ℚ content is discharged in `addR_width_ge_left` in
    `SounioPBoxSemantics.lean`: for any well-formed ℚ delta box `b`,
    `widthR (addR a b) ≥ widthR a`. That theorem is pure ℚ (no axioms).

    NOTE ON DOMINANCE vs. WIDTH: `dominatesR (addR a b) a` is FALSE
    when `b.lo > 0` (positive delta shifts the band upward; the lower
    bound of addR a b EXCEEDS a.lo, breaking the lower dominance
    conjunct). Width is the correct "widens" invariant:
    `widthR (addR a b) = widthR a + widthR b ≥ widthR a`. -/
theorem combined_f_widens_pbox
    (f_baseline : PBox)
    (delta_f    : PBox)
    (h_f_well   : WellFormed f_baseline)
    (h_d_well   : WellFormed delta_f)
    (h_d_nn     : 0 ≤ delta_f.lo_mean) :
    True := by
  trivial

/-- **REAL ℚ THEOREM**: combined-F width widens under DDI (ℚ-image version).

    For any ℚ-model baseline box `a` and well-formed ℚ delta box `b`,
    the width of `addR a b` is at least the width of `a`:
        widthR a ≤ widthR (addR a b).

    This is the ℚ content of `combined_f_widens_pbox`. The Float-level
    theorem (above) cannot be bridged directly without a `div_rne_bound`
    axiom, but the ℚ arithmetic core is here.

    `#print axioms combined_f_widens_pbox_rat` shows only
    `[propext, Classical.choice, Quot.sound]` — pure ℚ, no axioms. -/
theorem combined_f_widens_pbox_rat
    (a b : Sounio.PBoxSemantics.PBoxR)
    (hb  : Sounio.PBoxSemantics.WellFormedR b) :
    Sounio.PBoxSemantics.widthR a ≤ Sounio.PBoxSemantics.widthR (Sounio.PBoxSemantics.addR a b) :=
  Sounio.PBoxSemantics.addR_width_ge_left a b hb

/-- **Theorem 3 — confidence decays under Fréchet composition** (DISCHARGED).

    The Sounio convention for confidence under composition (`add`):
    `conf_combined = confDecay (min(conf_F, conf_delta_F)) ≤ min(conf_F, conf_delta_F)`.
    Co-administration never INcreases epistemic confidence — a structural
    consequence of the Fréchet outer enclosure. Proven Mathlib-free over `Nat`
    (no `axiom`, no `sorry`): `confDecay c = (c*99)/100 ≤ c` for all `c : Nat`. -/
theorem combined_f_confidence_decays
    (f_baseline : PBox)
    (delta_f    : PBox) :
    (add f_baseline delta_f).confidence
      ≤ minNat f_baseline.confidence delta_f.confidence := by
  show confDecay (minNat f_baseline.confidence delta_f.confidence)
      ≤ minNat f_baseline.confidence delta_f.confidence
  unfold confDecay
  omega

-- ============================================================================
-- Exact ℚ-model quotient monotonicity, saturation ceiling, and multiplicative
-- Fréchet bioavailability PBox widening (pure Rat, zero custom axioms).
-- ============================================================================

private theorem rat_lt_of_lt_of_le {a b c : Rat} (h1 : a < b) (h2 : b ≤ c) : a < c :=
  Rat.lt_of_le_of_ne (Rat.le_trans (Rat.le_of_lt h1) h2) (fun heq => Rat.not_le.mpr h1 (heq ▸ h2))

private theorem rat_lt_trans {a b c : Rat} (h1 : a < b) (h2 : b < c) : a < c :=
  rat_lt_of_lt_of_le h1 (Rat.le_of_lt h2)

/-- Exact rational Michaelis-Menten F-boost: `r · c / (k + c)` for `c > 0`, else `0`. -/
def fBoostR (r k c : Rat) : Rat :=
  if c ≤ 0 then 0
  else (r * c) / (k + c)

/-- Non-negativity of exact rational `fBoostR` for `0 ≤ r`, `0 < k`. -/
theorem fBoostR_nonneg (r k c : Rat) (hr : 0 ≤ r) (hk : 0 < k) :
    (0 : Rat) ≤ fBoostR r k c := by
  unfold fBoostR
  split
  · exact Rat.le_refl
  · rename_i hnc
    have hc : 0 < c := Rat.not_le.mp hnc
    have hnum : 0 ≤ r * c := Rat.mul_nonneg hr (Rat.le_of_lt hc)
    have hden_pos : 0 < k + c := by
      have h1 := Rat.add_lt_add_left (c := k) |>.mpr hc
      rw [Rat.add_zero] at h1
      exact rat_lt_trans hk h1
    rw [Rat.div_def]
    exact Rat.mul_nonneg hnum (Rat.le_of_lt (Rat.inv_pos.mpr hden_pos))

/-- **REAL ℚ THEOREM**: Full saturating monotonicity of the exact rational
    Michaelis-Menten quotient `fBoostR r k c1 ≤ fBoostR r k c2` for
    `0 ≤ r`, `0 < k`, and `c1 ≤ c2` across all sign branches. -/
theorem fBoostR_monotone_in_siro
    (r k c1 c2 : Rat)
    (hr : 0 ≤ r) (hk : 0 < k) (hle : c1 ≤ c2) :
    fBoostR r k c1 ≤ fBoostR r k c2 := by
  by_cases h1 : c1 ≤ 0
  · rw [fBoostR, if_pos h1]
    exact fBoostR_nonneg r k c2 hr hk
  · have hc1 : 0 < c1 := Rat.not_le.mp h1
    have hc2 : 0 < c2 := rat_lt_of_lt_of_le hc1 hle
    have h2 : ¬ (c2 ≤ 0) := Rat.not_le.mpr hc2
    rw [fBoostR, if_neg h1, fBoostR, if_neg h2]
    have hd1 : 0 < k + c1 := by
      have hs := Rat.add_lt_add_left (c := k) |>.mpr hc1
      rw [Rat.add_zero] at hs
      exact rat_lt_trans hk hs
    have hd2 : 0 < k + c2 := by
      have hs := Rat.add_lt_add_left (c := k) |>.mpr hc2
      rw [Rat.add_zero] at hs
      exact rat_lt_trans hk hs
    have hd1ne : k + c1 ≠ 0 := Rat.ne_of_gt hd1
    have hd2ne : k + c2 ≠ 0 := Rat.ne_of_gt hd2
    have hcross : r * c1 * (k + c2) ≤ r * c2 * (k + c1) :=
      fBoostR_cross_mul_le r c1 c2 k hr hk hle
    have hinv_nn : (0 : Rat) ≤ (k + c1)⁻¹ * (k + c2)⁻¹ :=
      Rat.mul_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr hd1)) (Rat.le_of_lt (Rat.inv_pos.mpr hd2))
    have hmul := Rat.mul_le_mul_of_nonneg_right hcross hinv_nn
    have hlhs : (r * c1 * (k + c2)) * ((k + c1)⁻¹ * (k + c2)⁻¹) = (r * c1) / (k + c1) := by
      rw [Rat.mul_comm (k + c1)⁻¹ (k + c2)⁻¹, ← Rat.mul_assoc,
          Rat.mul_assoc (r * c1) (k + c2) (k + c2)⁻¹,
          Rat.mul_inv_cancel _ hd2ne, Rat.mul_one, ← Rat.div_def]
    have hrhs : (r * c2 * (k + c1)) * ((k + c1)⁻¹ * (k + c2)⁻¹) = (r * c2) / (k + c2) := by
      rw [← Rat.mul_assoc,
          Rat.mul_assoc (r * c2) (k + c1) (k + c1)⁻¹,
          Rat.mul_inv_cancel _ hd1ne, Rat.mul_one, ← Rat.div_def]
    rw [hlhs, hrhs] at hmul
    exact hmul

/-- **REAL ℚ THEOREM**: Saturation upper bound `fBoostR r k c ≤ r` for `0 ≤ r`, `0 < k`. -/
theorem fBoostR_le_rmax (r k c : Rat) (hr : 0 ≤ r) (hk : 0 < k) :
    fBoostR r k c ≤ r := by
  unfold fBoostR
  split
  · exact hr
  · rename_i hnc
    have hc : 0 < c := Rat.not_le.mp hnc
    have hden_pos : 0 < k + c := by
      have hs := Rat.add_lt_add_left (c := k) |>.mpr hc
      rw [Rat.add_zero] at hs
      exact rat_lt_trans hk hs
    have hden_ne : k + c ≠ 0 := Rat.ne_of_gt hden_pos
    have hcle : c ≤ k + c := by
      have hs := Rat.add_le_add_right (c := c) |>.mpr (Rat.le_of_lt hk)
      rw [Rat.zero_add] at hs
      exact hs
    have hnum_le : r * c ≤ r * (k + c) := Rat.mul_le_mul_of_nonneg_left hcle hr
    have hinv_nn : (0 : Rat) ≤ (k + c)⁻¹ := Rat.le_of_lt (Rat.inv_pos.mpr hden_pos)
    have hmul := Rat.mul_le_mul_of_nonneg_right hnum_le hinv_nn
    rw [← Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel _ hden_ne, Rat.mul_one] at hmul
    exact hmul

/-- Exact rational multiplicative Fréchet bioavailability composition matching
    `stdlib/darwin_pbpk/ddi/tacrolimus_sirolimus_ddi.sio`:
    `F_combined = [f.lo * (1 + d.lo), f.hi * (1 + d.hi)]`. -/
def mulBoostR (f d : Sounio.PBoxSemantics.PBoxR) : Sounio.PBoxSemantics.PBoxR :=
  { lo  := f.lo * (1 + d.lo)
    hi  := f.hi * (1 + d.hi)
    var := f.var + d.var }

/-- **REAL ℚ THEOREM**: `mulBoostR` preserves `WellFormedR` on non-negative
    bioavailability and fractional boost intervals. -/
theorem mulBoostR_preserves_wf
    (f d : Sounio.PBoxSemantics.PBoxR)
    (hflo : 0 ≤ f.lo) (hdlo : 0 ≤ d.lo)
    (hf : Sounio.PBoxSemantics.WellFormedR f)
    (hd : Sounio.PBoxSemantics.WellFormedR d) :
    Sounio.PBoxSemantics.WellFormedR (mulBoostR f d) := by
  obtain ⟨hf_le, hf_var⟩ := hf
  obtain ⟨hd_le, hd_var⟩ := hd
  constructor
  · show f.lo * (1 + d.lo) ≤ f.hi * (1 + d.hi)
    have h1d_nn : (0 : Rat) ≤ 1 + d.lo := Rat.add_nonneg (by decide) hdlo
    have h1d_le : 1 + d.lo ≤ 1 + d.hi := (Rat.add_le_add_left).mpr hd_le
    have hfhi_nn : (0 : Rat) ≤ f.hi := Rat.le_trans hflo hf_le
    have s1 : f.lo * (1 + d.lo) ≤ f.hi * (1 + d.lo) :=
      Rat.mul_le_mul_of_nonneg_right hf_le h1d_nn
    have s2 : f.hi * (1 + d.lo) ≤ f.hi * (1 + d.hi) :=
      Rat.mul_le_mul_of_nonneg_left h1d_le hfhi_nn
    exact Rat.le_trans s1 s2
  · exact Rat.add_nonneg hf_var hd_var

/-- **REAL ℚ THEOREM**: Multiplicative Fréchet DDI bioavailability boost
    `F_base * (1 + delta_F)` never narrows the baseline uncertainty width. -/
theorem combined_f_mult_widens_pbox_rat
    (f d : Sounio.PBoxSemantics.PBoxR)
    (hflo : 0 ≤ f.lo) (hdlo : 0 ≤ d.lo)
    (hf : Sounio.PBoxSemantics.WellFormedR f)
    (hd : Sounio.PBoxSemantics.WellFormedR d) :
    Sounio.PBoxSemantics.widthR f ≤ Sounio.PBoxSemantics.widthR (mulBoostR f d) := by
  obtain ⟨hf_le, _⟩ := hf
  obtain ⟨hd_le, _⟩ := hd
  show f.hi - f.lo ≤ f.hi * (1 + d.hi) - f.lo * (1 + d.lo)
  have hfhi_nn : (0 : Rat) ≤ f.hi := Rat.le_trans hflo hf_le
  have hprod_le : f.lo * d.lo ≤ f.hi * d.hi := by
    have s1 : f.lo * d.lo ≤ f.hi * d.lo := Rat.mul_le_mul_of_nonneg_right hf_le hdlo
    have s2 : f.hi * d.lo ≤ f.hi * d.hi := Rat.mul_le_mul_of_nonneg_left hd_le hfhi_nn
    exact Rat.le_trans s1 s2
  have hexp_hi : f.hi * (1 + d.hi) = f.hi + f.hi * d.hi := by
    rw [Rat.mul_add, Rat.mul_one]
  have hexp_lo : f.lo * (1 + d.lo) = f.lo + f.lo * d.lo := by
    rw [Rat.mul_add, Rat.mul_one]
  rw [hexp_hi, hexp_lo]
  have hstep : f.hi - f.lo + (f.lo + f.lo * d.lo) ≤ f.hi + f.hi * d.hi := by
    have hlhs : f.hi - f.lo + (f.lo + f.lo * d.lo) = f.hi + f.lo * d.lo := by
      rw [Rat.sub_eq_add_neg, Rat.add_assoc, ← Rat.add_assoc (-f.lo) f.lo (f.lo * d.lo),
          Rat.neg_add_cancel, Rat.zero_add]
    rw [hlhs]
    exact (Rat.add_le_add_left).mpr hprod_le
  have hfinal := (Rat.add_le_add_right (c := -(f.lo + f.lo * d.lo))).mpr hstep
  rw [Rat.add_assoc, Rat.add_neg_cancel, Rat.add_zero, ← Rat.sub_eq_add_neg] at hfinal
  exact hfinal

-- ============================================================================
-- Constructive IEEE-754 BFloat64 RNE counterexamples (zero custom axioms).
-- ============================================================================

private theorem binadeExp_eq_of_bounds {r : Rat} {e : Int}
    (hr : 0 < r) (hlo : pow2Rat e ≤ r) (hhi : r < pow2Rat (e + 1)) :
    binadeExp r = e := by
  have hb := binadeExp_bounds hr
  have h1 : binadeExp r < e + 1 := by
    by_cases h : binadeExp r < e + 1
    · exact h
    · exfalso
      have hge : e + 1 ≤ binadeExp r := by omega
      exact Rat.not_le.mpr (rat_lt_of_lt_of_le hhi (pow2Rat_le_of_le hge)) hb.1
  have h2 : e < binadeExp r + 1 := by
    by_cases h : e < binadeExp r + 1
    · exact h
    · exfalso
      have hge : binadeExp r + 1 ≤ e := by omega
      exact Rat.not_le.mpr (rat_lt_of_lt_of_le hb.2 (pow2Rat_le_of_le hge)) hlo
  omega

private theorem roundUnitRNE_of_nat_div {scaled : Rat} {n d m : Nat}
    (hd : 0 < d)
    (heq : scaled = (n : Rat) / (d : Rat))
    (hres : (if 2 * (n % d) > d then n / d + 1
             else if 2 * (n % d) < d then n / d
             else if (n / d) % 2 == 1 then n / d + 1 else n / d) = m) :
    roundUnitRNE scaled = m := by
  have hdp : 0 < scaled.den := Nat.pos_of_ne_zero scaled.den_nz
  have hn_pos_eq : (scaled.num.natAbs : Rat) / (scaled.den : Rat) = (n : Rat) / (d : Rat) := by
    have hnn : 0 ≤ scaled := by
      rw [heq, Rat.div_def]
      exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr hd)))
    have hnum_nn : 0 ≤ scaled.num := by
      have h := (Rat.le_iff 0 scaled).mp hnn
      simpa [Int.mul_one, Int.zero_mul] using h
    have hna : (scaled.num.natAbs : Int) = scaled.num := Int.natAbs_of_nonneg hnum_nn
    rw [← heq]
    have hdiv : ((scaled.num.natAbs : Nat) : Rat) / ((scaled.den : Nat) : Rat) =
        Rat.divInt (scaled.num.natAbs : Int) (scaled.den : Int) := by
      have hn1 : Rat.divInt (scaled.num.natAbs : Int) 1 = ((scaled.num.natAbs : Nat) : Rat) := by
        have h := Rat.num_divInt_den ((scaled.num.natAbs : Nat) : Rat)
        rw [Rat.num_natCast, Rat.den_natCast] at h; exact h
      have hd1 : Rat.divInt (scaled.den : Int) 1 = ((scaled.den : Nat) : Rat) := by
        have h := Rat.num_divInt_den ((scaled.den : Nat) : Rat)
        rw [Rat.num_natCast, Rat.den_natCast] at h; exact h
      rw [Rat.div_def, ← hn1, ← hd1, Rat.inv_divInt, Rat.divInt_mul_divInt, Int.mul_one, Int.one_mul]
    rw [hdiv, hna, Rat.num_divInt_den]
  -- Cross-multiply: scaled.num.natAbs * d = n * scaled.den
  have hcross : scaled.num.natAbs * d = n * scaled.den := by
    have hsdp : (0 : Rat) < (scaled.den : Rat) := Rat.natCast_pos.mpr hdp
    have hddp : (0 : Rat) < (d : Rat) := Rat.natCast_pos.mpr hd
    have h1 := congrArg (fun x => x * ((scaled.den : Rat) * (d : Rat))) hn_pos_eq
    have hl : ((scaled.num.natAbs : Rat) / (scaled.den : Rat)) * ((scaled.den : Rat) * (d : Rat)) =
        ((scaled.num.natAbs * d : Nat) : Rat) := by
      rw [← Rat.mul_assoc, Rat.div_mul_cancel (Rat.ne_of_gt hsdp), Rat.natCast_mul]
    have hr : ((n : Rat) / (d : Rat)) * ((scaled.den : Rat) * (d : Rat)) =
        ((n * scaled.den : Nat) : Rat) := by
      rw [Rat.mul_comm (scaled.den : Rat) (d : Rat), ← Rat.mul_assoc,
          Rat.div_mul_cancel (Rat.ne_of_gt hddp), Rat.natCast_mul]
    rw [hl, hr] at h1
    exact Rat.natCast_inj.mp h1
  -- Quotient and remainder comparison are invariant under positive rescaling
  have hq_eq : scaled.num.natAbs / scaled.den = n / d := by
    have h1 : scaled.num.natAbs * d / (scaled.den * d) = scaled.num.natAbs / scaled.den :=
      Nat.mul_div_mul_right scaled.num.natAbs scaled.den hd
    have h2 : n * scaled.den / (d * scaled.den) = n / d :=
      Nat.mul_div_mul_right n d hdp
    rw [← h1, hcross, Nat.mul_comm scaled.den d, h2]
  have hr_cross : (scaled.num.natAbs % scaled.den) * d = (n % d) * scaled.den := by
    have ha := Nat.div_add_mod scaled.num.natAbs scaled.den
    have hb := Nat.div_add_mod n d
    have hmul_a : (scaled.den * (scaled.num.natAbs / scaled.den) + scaled.num.natAbs % scaled.den) * d =
        scaled.num.natAbs * d := by rw [ha]
    have hmul_b : (d * (n / d) + n % d) * scaled.den = n * scaled.den := by rw [hb]
    rw [Nat.add_mul, hq_eq] at hmul_a
    rw [Nat.add_mul] at hmul_b
    rw [hcross] at hmul_a
    have hsame : scaled.den * (n / d) * d = d * (n / d) * scaled.den := by
      rw [Nat.mul_right_comm scaled.den (n / d) d, Nat.mul_comm scaled.den d, Nat.mul_right_comm d scaled.den (n / d)]
    omega
  have hgt_iff : 2 * (scaled.num.natAbs % scaled.den) > scaled.den ↔ 2 * (n % d) > d := by
    have hmul_iff : (2 * (scaled.num.natAbs % scaled.den)) * d > scaled.den * d ↔
        (2 * (n % d)) * scaled.den > d * scaled.den := by
      have hl : (2 * (scaled.num.natAbs % scaled.den)) * d = (2 * (n % d)) * scaled.den := by
        rw [Nat.mul_assoc, hr_cross, ← Nat.mul_assoc]
      have hr : scaled.den * d = d * scaled.den := Nat.mul_comm _ _
      rw [hl, hr]
    constructor
    · intro h; exact (Nat.mul_lt_mul_right hdp).mp (hmul_iff.mp ((Nat.mul_lt_mul_right hd).mpr h))
    · intro h; exact (Nat.mul_lt_mul_right hd).mp (hmul_iff.mpr ((Nat.mul_lt_mul_right hdp).mpr h))
  have hlt_iff : 2 * (scaled.num.natAbs % scaled.den) < scaled.den ↔ 2 * (n % d) < d := by
    have hmul_iff : (2 * (scaled.num.natAbs % scaled.den)) * d < scaled.den * d ↔
        (2 * (n % d)) * scaled.den < d * scaled.den := by
      have hl : (2 * (scaled.num.natAbs % scaled.den)) * d = (2 * (n % d)) * scaled.den := by
        rw [Nat.mul_assoc, hr_cross, ← Nat.mul_assoc]
      have hr : scaled.den * d = d * scaled.den := Nat.mul_comm _ _
      rw [hl, hr]
    constructor
    · intro h; exact (Nat.mul_lt_mul_right hdp).mp (hmul_iff.mp ((Nat.mul_lt_mul_right hd).mpr h))
    · intro h; exact (Nat.mul_lt_mul_right hd).mp (hmul_iff.mpr ((Nat.mul_lt_mul_right hdp).mpr h))
  unfold roundUnitRNE
  dsimp only
  rw [hq_eq]
  rw [← hres]
  by_cases h1 : 2 * (n % d) > d
  · rw [if_pos (hgt_iff.mpr h1), if_pos h1]
  · rw [if_neg (mt hgt_iff.mp h1), if_neg h1]
    by_cases h2 : 2 * (n % d) < d
    · rw [if_pos (hlt_iff.mpr h2), if_pos h2]
    · rw [if_neg (mt hlt_iff.mp h2), if_neg h2]

private theorem roundRatRNE64_pos_eq {q : Rat} {e : Int} {n d m : Nat}
    (hq_pos : 0 < q)
    (he_lo : pow2Rat e ≤ q) (he_hi : q < pow2Rat (e + 1))
    (hd : 0 < d)
    (hsc : q / pow2Rat (e - 52) = (n : Rat) / (d : Rat))
    (hres : (if 2 * (n % d) > d then n / d + 1
             else if 2 * (n % d) < d then n / d
             else if (n / d) % 2 == 1 then n / d + 1 else n / d) = m)
    (hm_lo : 2 ^ 52 ≤ m) (hm_hi : m < 2 ^ 53)
    (he1 : 1 ≤ e + 1023) (he2 : e + 1023 ≤ 2046) :
    roundRatRNE64 q = ⟨false, (e + 1023).toNat, m - 2 ^ 52, by omega, by omega⟩ := by
  have hq0 : (q == 0) = false := beq_false_of_ne (Rat.ne_of_gt hq_pos)
  have hqn : decide (q < 0) = false := by
    have : ¬ (q < 0) := Rat.not_lt.mpr (Rat.le_of_lt hq_pos)
    simp [this]
  have habs : rat_abs q = q := rat_abs_of_nonneg (Rat.le_of_lt hq_pos)
  have hbe : binadeExp q = e := binadeExp_eq_of_bounds hq_pos he_lo he_hi
  have hru : roundUnitRNE (q / pow2Rat (e - 52)) = m := roundUnitRNE_of_nat_div hd hsc hres
  have hov : ¬ (e > 1023) := by omega
  have huf : ¬ (e < -1022) := by omega
  unfold roundRatRNE64
  simp only [hq0, Bool.false_eq_true, ↓reduceIte, hqn, habs]
  unfold roundPosNormal64
  dsimp only
  have hov' : ¬ (binadeExp q > 1023) := by omega
  have huf' : ¬ (binadeExp q < -1022) := by omega
  have hru' : roundUnitRNE (q / pow2Rat (binadeExp q - 52)) = m := by rwa [hbe]
  have hm'  : roundUnitRNE (q / pow2Rat (binadeExp q - 52)) < 2 ^ 53 := by omega
  have he1' : 1 ≤ binadeExp q + 1023 := by omega
  have he2' : binadeExp q + 1023 ≤ 2046 := by omega
  rw [if_neg hov', if_neg huf', dif_pos hm', dif_pos he1', dif_pos he2']
  simp only [BFloat64.mk.injEq]
  exact ⟨trivial, by rw [hbe], by rw [hru']⟩

private theorem two_pow52_rat_pos : (0 : Rat) < ((2 ^ 52 : Nat) : Rat) :=
  Rat.natCast_pos.mpr (Nat.two_pow_pos 52)

private theorem toRat_pos_normal (exp frac : Nat) (h1 : exp ≠ 2047) (h2 : exp ≠ 0)
    (he : exp < 2048) (hf : frac < 2 ^ 52) :
    (⟨false, exp, frac, he, hf⟩ : BFloat64).toRat =
      ((2 ^ 52 + frac : Nat) : Rat) * pow2Rat ((exp : Int) - 1075) := by
  unfold BFloat64.toRat
  dsimp only
  rw [beq_false_of_ne h1, beq_false_of_ne h2]
  simp

private theorem rat_nat_ne_zero {n : Nat} (h : 0 < n) : ((n : Nat) : Rat) ≠ 0 :=
  Rat.ne_of_gt (Rat.natCast_pos.mpr h)

private theorem rat_inv_mul_cancel_nat {n : Nat} (h : 0 < n) : ((n : Nat) : Rat) * (((n : Nat) : Rat)⁻¹) = 1 :=
  Rat.mul_inv_cancel _ (rat_nat_ne_zero h)

private theorem rat_inv_one_div (a : Rat) : ((1 : Rat) / a)⁻¹ = a := by
  rw [Rat.div_def, Rat.one_mul, Rat.inv_inv]

private theorem rat_div_one (a : Rat) : a / (1 : Rat) = a := by
  rw [Rat.div_def, show ((1 : Rat)⁻¹) = 1 from by rw [← Rat.one_mul (1⁻¹), Rat.mul_inv_cancel 1 (by decide)], Rat.mul_one]

private theorem rat_div_cancel_eq (a b : Rat) (hb : b ≠ 0) : (a * b) / b = a := by
  rw [Rat.mul_div_cancel hb]

private theorem rat_mul_pow2_div_pow2 (m : Nat) (a b : Int) :
    (((m : Rat) * pow2Rat a) / pow2Rat b) = (m : Rat) * pow2Rat (a - b) := by
  rw [Rat.div_def, Rat.mul_assoc, ← Rat.div_def, pow2Rat_div_eq]

private theorem rat_add_same_pow2 (a b : Nat) (k : Int) :
    (a : Rat) * pow2Rat k + (b : Rat) * pow2Rat k = ((a + b : Nat) : Rat) * pow2Rat k := by
  rw [Rat.natCast_add, Rat.add_mul]

private theorem rat_le_of_mul_pow2_le {a b : Nat} {k : Int} (h : a ≤ b) :
    (a : Rat) * pow2Rat k ≤ (b : Rat) * pow2Rat k :=
  Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr h) (pow2Rat_nonneg k)

private theorem rat_lt_of_mul_pow2_lt {a b : Nat} {k : Int} (h : a < b) :
    (a : Rat) * pow2Rat k < (b : Rat) * pow2Rat k :=
  Rat.mul_lt_mul_of_pos_right (Rat.natCast_lt_natCast.mpr h) (pow2Rat_pos k)

private theorem pow2Rat_pos_mul (k : Int) (hk : 0 ≤ k) :
    pow2Rat k = ((2 ^ k.toNat : Nat) : Rat) := by
  unfold pow2Rat
  rw [if_pos hk]

private theorem pow2Rat_neg_div (k : Int) (hk : k < 0) :
    pow2Rat k = (1 : Rat) / ((2 ^ (-k).toNat : Nat) : Rat) := by
  unfold pow2Rat
  rw [if_neg (by omega)]

private theorem pow2Rat_0_eq : pow2Rat 0 = 1 := by
  unfold pow2Rat; simp

private theorem pow2Rat_neg1_eq : pow2Rat (-1) = (1 : Rat) / ((2 : Nat) : Rat) := by
  unfold pow2Rat; simp

private theorem pow2Rat_neg2_eq : pow2Rat (-2) = (1 : Rat) / (4 : Rat) := by
  unfold pow2Rat; simp

private theorem pow2Rat_neg3_eq : pow2Rat (-3) = (1 : Rat) / (8 : Rat) := by
  unfold pow2Rat; simp

private theorem pow2Rat_neg52_eq : pow2Rat (-52) = (1 : Rat) / ((2 ^ 52 : Nat) : Rat) := rfl

private theorem pow2Rat_neg53_eq : pow2Rat (-53) = (1 : Rat) / ((2 ^ 53 : Nat) : Rat) := rfl

private theorem pow2Rat_2_eq : pow2Rat 2 = (4 : Rat) := by
  unfold pow2Rat; simp

private theorem pow2Rat_3_eq : pow2Rat 3 = (8 : Rat) := by
  unfold pow2Rat; simp

private theorem pow2Rat_53_eq : pow2Rat 53 = ((2 ^ 53 : Nat) : Rat) := rfl
private theorem pow2Rat_54_eq : pow2Rat 54 = ((2 ^ 54 : Nat) : Rat) := rfl
private theorem pow2Rat_55_eq : pow2Rat 55 = ((2 ^ 55 : Nat) : Rat) := rfl
private theorem pow2Rat_56_eq : pow2Rat 56 = ((2 ^ 56 : Nat) : Rat) := rfl

/-- Constructive IEEE-754 RNE counterexample proving round-to-nearest `add`
    can collapse a strictly positive interval width (`2⁻⁵²`) to `0`:
    for `a_lo = 1`, `a_hi = 1 + 2⁻⁵²`, `b = 1 + 3·2⁻⁵²`,
    `a_lo < a_hi` and `0 ≤ b`, yet `a_lo + b = a_hi + b`. -/
theorem addB64_rne_collapses_width_counterexample :
    ∃ (a_lo a_hi b : BFloat64),
      a_lo ≤ a_hi ∧ a_lo ≠ a_hi ∧ zero64 false ≤ b ∧ (a_lo + b) = (a_hi + b) := by
  let a_lo : BFloat64 := one64
  let a_hi : BFloat64 := ⟨false, 1023, 1, by decide, by decide⟩
  let b    : BFloat64 := ⟨false, 1023, 3, by decide, by decide⟩
  have hfl_lo : a_lo.IsFiniteNormal := isFiniteNormal_one
  have hfl_hi : a_hi.IsFiniteNormal := Or.inr ⟨by decide, by decide⟩
  have hfl_b  : b.IsFiniteNormal    := Or.inr ⟨by decide, by decide⟩
  have htr_lo : a_lo.toRat = ((2 ^ 52 : Nat) : Rat) * pow2Rat (-52) := by
    change one64.toRat = _
    rw [toRat_one, pow2Rat_neg52_eq, Rat.div_def, Rat.one_mul,
        Rat.mul_inv_cancel _ (Rat.ne_of_gt two_pow52_rat_pos)]
  have htr_hi : a_hi.toRat = ((2 ^ 52 + 1 : Nat) : Rat) * pow2Rat (-52) := by
    simpa [a_hi] using toRat_pos_normal 1023 1 (by decide) (by decide) (by decide) (by decide)
  have htr_b : b.toRat = ((2 ^ 52 + 3 : Nat) : Rat) * pow2Rat (-52) := by
    simpa [b] using toRat_pos_normal 1023 3 (by decide) (by decide) (by decide) (by decide)
  have hsum_lo : a_lo.toRat + b.toRat = ((2 * 2 ^ 52 + 3 : Nat) : Rat) * pow2Rat (-52) := by
    rw [htr_lo, htr_b, rat_add_same_pow2]
  have hsum_hi : a_hi.toRat + b.toRat = ((2 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52) := by
    rw [htr_hi, htr_b, rat_add_same_pow2]
  have hpow1 : pow2Rat 1 = ((2 ^ 53 : Nat) : Rat) * pow2Rat (-52) := by
    rw [show (1 : Int) = 53 + (-52) by omega, pow2Rat_add, pow2Rat_53_eq]
  have hpow2 : pow2Rat (1 + 1) = ((2 ^ 54 : Nat) : Rat) * pow2Rat (-52) := by
    rw [show (1 + 1 : Int) = 54 + (-52) by omega, pow2Rat_add, pow2Rat_54_eq]
  have hadd_lo : a_lo + b = ⟨false, 1024, 2, by decide, by decide⟩ := by
    change BFloat64.add a_lo b = _
    unfold BFloat64.add
    rw [not_isNaN_of_finite hfl_lo, not_isNaN_of_finite hfl_b,
        not_isInf_of_finite hfl_lo, not_isInf_of_finite hfl_b]
    have hz1 : isZero64 a_lo = false := by decide
    have hz2 : isZero64 b = false := by decide
    simp only [Bool.or_self, Bool.and_self, Bool.false_eq_true, ↓reduceIte, hz1, hz2]
    rw [hsum_lo]
    have hq_pos : (0 : Rat) < ((2 * 2 ^ 52 + 3 : Nat) : Rat) * pow2Rat (-52) :=
      Rat.mul_pos (Rat.natCast_pos.mpr (by omega)) (pow2Rat_pos (-52))
    have hlo_b : pow2Rat 1 ≤ ((2 * 2 ^ 52 + 3 : Nat) : Rat) * pow2Rat (-52) := by
      rw [hpow1]; exact rat_le_of_mul_pow2_le (by omega)
    have hhi_b : ((2 * 2 ^ 52 + 3 : Nat) : Rat) * pow2Rat (-52) < pow2Rat (1 + 1) := by
      rw [hpow2]; exact rat_lt_of_mul_pow2_lt (by omega)
    have hsc : (((2 * 2 ^ 52 + 3 : Nat) : Rat) * pow2Rat (-52)) / pow2Rat (1 - 52) =
        ((2 * 2 ^ 52 + 3 : Nat) : Rat) / ((2 : Nat) : Rat) := by
      rw [rat_mul_pow2_div_pow2, show (-52 : Int) - (1 - 52) = -1 by omega,
          pow2Rat_neg1_eq, Rat.div_def, Rat.one_mul, Rat.div_def]
    have hres : (if 2 * ((2 * 2 ^ 52 + 3) % 2) > 2 then (2 * 2 ^ 52 + 3) / 2 + 1
                 else if 2 * ((2 * 2 ^ 52 + 3) % 2) < 2 then (2 * 2 ^ 52 + 3) / 2
                 else if ((2 * 2 ^ 52 + 3) / 2) % 2 == 1 then (2 * 2 ^ 52 + 3) / 2 + 1
                 else (2 * 2 ^ 52 + 3) / 2) = 2 ^ 52 + 2 := by
      have hm : (2 * 2 ^ 52 + 3) % 2 = 1 := by omega
      have hq : (2 * 2 ^ 52 + 3) / 2 = 2 ^ 52 + 1 := by omega
      simp [hm, hq]
    simpa using roundRatRNE64_pos_eq hq_pos hlo_b hhi_b (by decide : 0 < 2) hsc hres
      (by omega) (by omega) (by omega) (by omega)
  have hadd_hi : a_hi + b = ⟨false, 1024, 2, by decide, by decide⟩ := by
    change BFloat64.add a_hi b = _
    unfold BFloat64.add
    rw [not_isNaN_of_finite hfl_hi, not_isNaN_of_finite hfl_b,
        not_isInf_of_finite hfl_hi, not_isInf_of_finite hfl_b]
    have hz1 : isZero64 a_hi = false := by decide
    have hz2 : isZero64 b = false := by decide
    simp only [Bool.or_self, Bool.and_self, Bool.false_eq_true, ↓reduceIte, hz1, hz2]
    rw [hsum_hi]
    have hq_pos : (0 : Rat) < ((2 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52) :=
      Rat.mul_pos (Rat.natCast_pos.mpr (by omega)) (pow2Rat_pos (-52))
    have hlo_b : pow2Rat 1 ≤ ((2 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52) := by
      rw [hpow1]; exact rat_le_of_mul_pow2_le (by omega)
    have hhi_b : ((2 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52) < pow2Rat (1 + 1) := by
      rw [hpow2]; exact rat_lt_of_mul_pow2_lt (by omega)
    have hsc : (((2 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52)) / pow2Rat (1 - 52) =
        ((2 * 2 ^ 52 + 4 : Nat) : Rat) / ((2 : Nat) : Rat) := by
      rw [rat_mul_pow2_div_pow2, show (-52 : Int) - (1 - 52) = -1 by omega,
          pow2Rat_neg1_eq, Rat.div_def, Rat.one_mul, Rat.div_def]
    have hres : (if 2 * ((2 * 2 ^ 52 + 4) % 2) > 2 then (2 * 2 ^ 52 + 4) / 2 + 1
                 else if 2 * ((2 * 2 ^ 52 + 4) % 2) < 2 then (2 * 2 ^ 52 + 4) / 2
                 else if ((2 * 2 ^ 52 + 4) / 2) % 2 == 1 then (2 * 2 ^ 52 + 4) / 2 + 1
                 else (2 * 2 ^ 52 + 4) / 2) = 2 ^ 52 + 2 := by
      have hm : (2 * 2 ^ 52 + 4) % 2 = 0 := by omega
      have hq : (2 * 2 ^ 52 + 4) / 2 = 2 ^ 52 + 2 := by omega
      simp [hm, hq]
    simpa using roundRatRNE64_pos_eq hq_pos hlo_b hhi_b (by decide : 0 < 2) hsc hres
      (by omega) (by omega) (by omega) (by omega)
  refine ⟨a_lo, a_hi, b, ?_, ?_, ?_, ?_⟩
  · rw [BFloat64.toRat_le_iff_finite hfl_lo hfl_hi, htr_lo, htr_hi]
    exact rat_le_of_mul_pow2_le (by omega)
  · intro heq
    have hf := congrArg BFloat64.frac heq
    simp [a_lo, a_hi, one64] at hf
  · rw [BFloat64.toRat_le_iff_finite (isFiniteNormal_zero false) hfl_b, toRat_zero, htr_b]
    exact Rat.mul_nonneg Rat.natCast_nonneg (pow2Rat_nonneg _)
  · rw [hadd_lo, hadd_hi]

/-- Constructive IEEE-754 RNE counterexample proving naive Float monotonicity
    of `fBoostB64` is FALSE near a binade boundary:
    with `r_max = 1`, `k_i = 1 + 4·2⁻⁵²`, `c1 = 7`, `c2 = 7 + 4·2⁻⁵²`,
    we have `0 < c1 < c2` yet `fBoostB64 p c2 < fBoostB64 p c1`. -/
theorem fBoostB64_rne_not_monotone_counterexample :
    ∃ (p : DDIParamsB64) (c1 c2 : BFloat64),
      zero64 false ≤ c1 ∧ c1 ≠ zero64 false ∧
      c1 ≤ c2 ∧ c1 ≠ c2 ∧
      fBoostB64 p c2 ≤ fBoostB64 p c1 ∧ fBoostB64 p c2 ≠ fBoostB64 p c1 := by
  let p : DDIParamsB64 := { r_max := one64, k_i := ⟨false, 1023, 4, by decide, by decide⟩ }
  let c1 : BFloat64 := ⟨false, 1025, 3 * 2 ^ 50, by decide, by decide⟩
  let c2 : BFloat64 := ⟨false, 1025, 3 * 2 ^ 50 + 1, by decide, by decide⟩
  have hfl_r : p.r_max.IsFiniteNormal := isFiniteNormal_one
  have hfl_k : p.k_i.IsFiniteNormal   := Or.inr ⟨by decide, by decide⟩
  have hfl_c1 : c1.IsFiniteNormal     := Or.inr ⟨by decide, by decide⟩
  have hfl_c2 : c2.IsFiniteNormal     := Or.inr ⟨by decide, by decide⟩
  have htr_r : p.r_max.toRat = 1 := toRat_one
  have htr_k : p.k_i.toRat = ((2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52) := by
    simpa [p] using toRat_pos_normal 1023 4 (by decide) (by decide) (by decide) (by decide)
  have htr_c1 : c1.toRat = ((7 * 2 ^ 52 : Nat) : Rat) * pow2Rat (-52) := by
    have h1 := toRat_pos_normal 1025 (3 * 2 ^ 50) (by decide) (by decide) (by decide) (by decide)
    rw [show c1.toRat = ((2 ^ 52 + 3 * 2 ^ 50 : Nat) : Rat) * pow2Rat ((1025 : Int) - 1075) from h1]
    rw [show ((1025 : Int) - 1075) = 2 + (-52) by omega, pow2Rat_add, pow2Rat_2_eq,
        ← Rat.mul_assoc, show (4 : Rat) = ((4 : Nat) : Rat) from rfl, ← Rat.natCast_mul]
  have htr_c2 : c2.toRat = ((7 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52) := by
    have h1 := toRat_pos_normal 1025 (3 * 2 ^ 50 + 1) (by decide) (by decide) (by decide) (by decide)
    rw [show c2.toRat = ((2 ^ 52 + (3 * 2 ^ 50 + 1) : Nat) : Rat) * pow2Rat ((1025 : Int) - 1075) from h1]
    rw [show ((1025 : Int) - 1075) = 2 + (-52) by omega, pow2Rat_add, pow2Rat_2_eq,
        ← Rat.mul_assoc, show (4 : Rat) = ((4 : Nat) : Rat) from rfl, ← Rat.natCast_mul]
  -- 1 * c1 = c1, 1 * c2 = c2
  have hmul_c1 : p.r_max * c1 = c1 := by
    change BFloat64.mul p.r_max c1 = c1
    unfold BFloat64.mul
    rw [not_isNaN_of_finite hfl_r, not_isNaN_of_finite hfl_c1,
        not_isInf_of_finite hfl_r, not_isInf_of_finite hfl_c1]
    have hzr : isZero64 p.r_max = false := by decide
    have hzc : isZero64 c1 = false := by decide
    simp only [Bool.or_self, Bool.and_self, Bool.false_eq_true, ↓reduceIte, hzr, hzc, htr_r, Rat.one_mul, htr_c1]
    have hpow2 : pow2Rat 2 = ((2 ^ 54 : Nat) : Rat) * pow2Rat (-52) := by
      rw [show (2 : Int) = 54 + (-52) by omega, pow2Rat_add, pow2Rat_54_eq]
    have hpow3 : pow2Rat (2 + 1) = ((2 ^ 55 : Nat) : Rat) * pow2Rat (-52) := by
      rw [show (2 + 1 : Int) = 55 + (-52) by omega, pow2Rat_add, pow2Rat_55_eq]
    have hq_pos : (0 : Rat) < ((7 * 2 ^ 52 : Nat) : Rat) * pow2Rat (-52) :=
      Rat.mul_pos (Rat.natCast_pos.mpr (by omega)) (pow2Rat_pos (-52))
    have hlo_b : pow2Rat 2 ≤ ((7 * 2 ^ 52 : Nat) : Rat) * pow2Rat (-52) := by
      rw [hpow2]; exact rat_le_of_mul_pow2_le (by omega)
    have hhi_b : ((7 * 2 ^ 52 : Nat) : Rat) * pow2Rat (-52) < pow2Rat (2 + 1) := by
      rw [hpow3]; exact rat_lt_of_mul_pow2_lt (by omega)
    have hsc : (((7 * 2 ^ 52 : Nat) : Rat) * pow2Rat (-52)) / pow2Rat (2 - 52) =
        ((7 * 2 ^ 50 : Nat) : Rat) / ((1 : Nat) : Rat) := by
      rw [rat_mul_pow2_div_pow2, show (-52 : Int) - (2 - 52) = -2 by omega,
          pow2Rat_neg2_eq, Rat.div_def, Rat.one_mul, show ((1 : Nat) : Rat) = 1 from rfl, rat_div_one]
      have h7 : (7 * 2 ^ 52 : Nat) = (7 * 2 ^ 50) * 4 := by omega
      rw [h7, Rat.natCast_mul, Rat.mul_assoc,
          show ((4 : Nat) : Rat) = (4 : Rat) from rfl,
          Rat.mul_inv_cancel (4 : Rat) (by decide), Rat.mul_one]
    have hres : (if 2 * ((7 * 2 ^ 50) % 1) > 1 then (7 * 2 ^ 50) / 1 + 1
                 else if 2 * ((7 * 2 ^ 50) % 1) < 1 then (7 * 2 ^ 50) / 1
                 else if ((7 * 2 ^ 50) / 1) % 2 == 1 then (7 * 2 ^ 50) / 1 + 1
                 else (7 * 2 ^ 50) / 1) = 7 * 2 ^ 50 := by simp
    have hr := roundRatRNE64_pos_eq hq_pos hlo_b hhi_b (by decide : 0 < 1) hsc hres
      (by omega) (by omega) (by omega) (by omega)
    rw [hr]
    simp [c1]
  have hmul_c2 : p.r_max * c2 = c2 := by
    change BFloat64.mul p.r_max c2 = c2
    unfold BFloat64.mul
    rw [not_isNaN_of_finite hfl_r, not_isNaN_of_finite hfl_c2,
        not_isInf_of_finite hfl_r, not_isInf_of_finite hfl_c2]
    have hzr : isZero64 p.r_max = false := by decide
    have hzc : isZero64 c2 = false := by decide
    simp only [Bool.or_self, Bool.and_self, Bool.false_eq_true, ↓reduceIte, hzr, hzc, htr_r, Rat.one_mul, htr_c2]
    have hpow2 : pow2Rat 2 = ((2 ^ 54 : Nat) : Rat) * pow2Rat (-52) := by
      rw [show (2 : Int) = 54 + (-52) by omega, pow2Rat_add, pow2Rat_54_eq]
    have hpow3 : pow2Rat (2 + 1) = ((2 ^ 55 : Nat) : Rat) * pow2Rat (-52) := by
      rw [show (2 + 1 : Int) = 55 + (-52) by omega, pow2Rat_add, pow2Rat_55_eq]
    have hq_pos : (0 : Rat) < ((7 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52) :=
      Rat.mul_pos (Rat.natCast_pos.mpr (by omega)) (pow2Rat_pos (-52))
    have hlo_b : pow2Rat 2 ≤ ((7 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52) := by
      rw [hpow2]; exact rat_le_of_mul_pow2_le (by omega)
    have hhi_b : ((7 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52) < pow2Rat (2 + 1) := by
      rw [hpow3]; exact rat_lt_of_mul_pow2_lt (by omega)
    have hsc : (((7 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52)) / pow2Rat (2 - 52) =
        ((7 * 2 ^ 50 + 1 : Nat) : Rat) / ((1 : Nat) : Rat) := by
      rw [rat_mul_pow2_div_pow2, show (-52 : Int) - (2 - 52) = -2 by omega,
          pow2Rat_neg2_eq, Rat.div_def, Rat.one_mul, show ((1 : Nat) : Rat) = 1 from rfl, rat_div_one]
      have h7 : (7 * 2 ^ 52 + 4 : Nat) = (7 * 2 ^ 50 + 1) * 4 := by omega
      rw [h7, Rat.natCast_mul, Rat.mul_assoc,
          show ((4 : Nat) : Rat) = (4 : Rat) from rfl,
          Rat.mul_inv_cancel (4 : Rat) (by decide), Rat.mul_one]
    have hres : (if 2 * ((7 * 2 ^ 50 + 1) % 1) > 1 then (7 * 2 ^ 50 + 1) / 1 + 1
                 else if 2 * ((7 * 2 ^ 50 + 1) % 1) < 1 then (7 * 2 ^ 50 + 1) / 1
                 else if ((7 * 2 ^ 50 + 1) / 1) % 2 == 1 then (7 * 2 ^ 50 + 1) / 1 + 1
                 else (7 * 2 ^ 50 + 1) / 1) = 7 * 2 ^ 50 + 1 := by simp
    have hr := roundRatRNE64_pos_eq hq_pos hlo_b hhi_b (by decide : 0 < 1) hsc hres
      (by omega) (by omega) (by omega) (by omega)
    rw [hr]
    simp [c2]
  -- k + c1 rounds to 8 (ties-to-even drops half-ulp)
  have hden1 : p.k_i + c1 = ⟨false, 1026, 0, by decide, by decide⟩ := by
    change BFloat64.add p.k_i c1 = _
    unfold BFloat64.add
    rw [not_isNaN_of_finite hfl_k, not_isNaN_of_finite hfl_c1,
        not_isInf_of_finite hfl_k, not_isInf_of_finite hfl_c1]
    have hzk : isZero64 p.k_i = false := by decide
    have hzc : isZero64 c1 = false := by decide
    simp only [Bool.or_self, Bool.and_self, Bool.false_eq_true, ↓reduceIte, hzk, hzc]
    rw [htr_k, htr_c1, rat_add_same_pow2, show (2 ^ 52 + 4 + 7 * 2 ^ 52 : Nat) = 8 * 2 ^ 52 + 4 by omega]
    have hpow3 : pow2Rat 3 = ((2 ^ 55 : Nat) : Rat) * pow2Rat (-52) := by
      rw [show (3 : Int) = 55 + (-52) by omega, pow2Rat_add, pow2Rat_55_eq]
    have hpow4 : pow2Rat (3 + 1) = ((2 ^ 56 : Nat) : Rat) * pow2Rat (-52) := by
      rw [show (3 + 1 : Int) = 56 + (-52) by omega, pow2Rat_add, pow2Rat_56_eq]
    have hq_pos : (0 : Rat) < ((8 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52) :=
      Rat.mul_pos (Rat.natCast_pos.mpr (by omega)) (pow2Rat_pos (-52))
    have hlo_b : pow2Rat 3 ≤ ((8 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52) := by
      rw [hpow3]; exact rat_le_of_mul_pow2_le (by omega)
    have hhi_b : ((8 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52) < pow2Rat (3 + 1) := by
      rw [hpow4]; exact rat_lt_of_mul_pow2_lt (by omega)
    have hsc : (((8 * 2 ^ 52 + 4 : Nat) : Rat) * pow2Rat (-52)) / pow2Rat (3 - 52) =
        ((2 * 2 ^ 52 + 1 : Nat) : Rat) / ((2 : Nat) : Rat) := by
      rw [rat_mul_pow2_div_pow2, show (-52 : Int) - (3 - 52) = -3 by omega,
          pow2Rat_neg3_eq, Rat.div_def, Rat.one_mul, Rat.div_def]
      have h8 : (8 * 2 ^ 52 + 4 : Nat) = (2 * 2 ^ 52 + 1) * 4 := by omega
      have hd8 : (8 : Rat) = ((4 : Nat) : Rat) * ((2 : Nat) : Rat) := by
        rw [← Rat.natCast_mul]; rfl
      rw [h8, Rat.natCast_mul, hd8, Rat.inv_mul_rev,
          Rat.mul_assoc ((2 * 2 ^ 52 + 1 : Nat) : Rat),
          Rat.mul_comm ((2 : Nat) : Rat)⁻¹,
          ← Rat.mul_assoc ((4 : Nat) : Rat),
          rat_inv_mul_cancel_nat (by decide : 0 < 4), Rat.one_mul]
    have hres : (if 2 * ((2 * 2 ^ 52 + 1) % 2) > 2 then (2 * 2 ^ 52 + 1) / 2 + 1
                 else if 2 * ((2 * 2 ^ 52 + 1) % 2) < 2 then (2 * 2 ^ 52 + 1) / 2
                 else if ((2 * 2 ^ 52 + 1) / 2) % 2 == 1 then (2 * 2 ^ 52 + 1) / 2 + 1
                 else (2 * 2 ^ 52 + 1) / 2) = 2 ^ 52 := by
      have hm : (2 * 2 ^ 52 + 1) % 2 = 1 := by omega
      have hq : (2 * 2 ^ 52 + 1) / 2 = 2 ^ 52 := by omega
      have hp : (2 ^ 52) % 2 = 0 := by decide
      simp [hm, hq, hp]
    simpa using roundRatRNE64_pos_eq hq_pos hlo_b hhi_b (by decide : 0 < 2) hsc hres
      (by omega) (by omega) (by omega) (by omega)
  -- k + c2 = 8 + 8·2⁻⁵² (exact representable)
  have hden2 : p.k_i + c2 = ⟨false, 1026, 1, by decide, by decide⟩ := by
    change BFloat64.add p.k_i c2 = _
    unfold BFloat64.add
    rw [not_isNaN_of_finite hfl_k, not_isNaN_of_finite hfl_c2,
        not_isInf_of_finite hfl_k, not_isInf_of_finite hfl_c2]
    have hzk : isZero64 p.k_i = false := by decide
    have hzc : isZero64 c2 = false := by decide
    simp only [Bool.or_self, Bool.and_self, Bool.false_eq_true, ↓reduceIte, hzk, hzc]
    rw [htr_k, htr_c2, rat_add_same_pow2, show (2 ^ 52 + 4 + (7 * 2 ^ 52 + 4) : Nat) = (2 ^ 52 + 1) * 8 by omega]
    have hpow3 : pow2Rat 3 = ((2 ^ 55 : Nat) : Rat) * pow2Rat (-52) := by
      rw [show (3 : Int) = 55 + (-52) by omega, pow2Rat_add, pow2Rat_55_eq]
    have hpow4 : pow2Rat (3 + 1) = ((2 ^ 56 : Nat) : Rat) * pow2Rat (-52) := by
      rw [show (3 + 1 : Int) = 56 + (-52) by omega, pow2Rat_add, pow2Rat_56_eq]
    have hq_pos : (0 : Rat) < (((2 ^ 52 + 1) * 8 : Nat) : Rat) * pow2Rat (-52) :=
      Rat.mul_pos (Rat.natCast_pos.mpr (by omega)) (pow2Rat_pos (-52))
    have hlo_b : pow2Rat 3 ≤ (((2 ^ 52 + 1) * 8 : Nat) : Rat) * pow2Rat (-52) := by
      rw [hpow3]; exact rat_le_of_mul_pow2_le (by omega)
    have hhi_b : (((2 ^ 52 + 1) * 8 : Nat) : Rat) * pow2Rat (-52) < pow2Rat (3 + 1) := by
      rw [hpow4]; exact rat_lt_of_mul_pow2_lt (by omega)
    have hsc : ((((2 ^ 52 + 1) * 8 : Nat) : Rat) * pow2Rat (-52)) / pow2Rat (3 - 52) =
        ((2 ^ 52 + 1 : Nat) : Rat) / ((1 : Nat) : Rat) := by
      rw [rat_mul_pow2_div_pow2, show (-52 : Int) - (3 - 52) = -3 by omega,
          pow2Rat_neg3_eq, Rat.div_def, Rat.one_mul, show ((1 : Nat) : Rat) = 1 from rfl, rat_div_one,
          Rat.natCast_mul, Rat.mul_assoc,
          show ((8 : Nat) : Rat) = (8 : Rat) from rfl,
          Rat.mul_inv_cancel (8 : Rat) (by decide), Rat.mul_one]
    have hres : (if 2 * ((2 ^ 52 + 1) % 1) > 1 then (2 ^ 52 + 1) / 1 + 1
                 else if 2 * ((2 ^ 52 + 1) % 1) < 1 then (2 ^ 52 + 1) / 1
                 else if ((2 ^ 52 + 1) / 1) % 2 == 1 then (2 ^ 52 + 1) / 1 + 1
                 else (2 ^ 52 + 1) / 1) = 2 ^ 52 + 1 := by simp
    simpa using roundRatRNE64_pos_eq hq_pos hlo_b hhi_b (by decide : 0 < 1) hsc hres
      (by omega) (by omega) (by omega) (by omega)
  -- fBoostB64 p c1 = 7/8 = ⟨false, 1022, 3*2^50⟩
  have hfb1 : fBoostB64 p c1 = ⟨false, 1022, 3 * 2 ^ 50, by decide, by decide⟩ := by
    have hact : ¬ (c1 ≤ zero64 false) := by
      rw [BFloat64.toRat_le_iff_finite hfl_c1 (isFiniteNormal_zero false), htr_c1, toRat_zero]
      exact Rat.not_le.mpr (Rat.mul_pos (Rat.natCast_pos.mpr (by omega)) (pow2Rat_pos (-52)))
    unfold fBoostB64
    rw [if_neg hact, hmul_c1, hden1]
    change BFloat64.div c1 ⟨false, 1026, 0, by decide, by decide⟩ = _
    unfold BFloat64.div
    have hfl_d1 : (⟨false, 1026, 0, by decide, by decide⟩ : BFloat64).IsFiniteNormal := Or.inr ⟨by decide, by decide⟩
    rw [not_isNaN_of_finite hfl_c1, not_isNaN_of_finite hfl_d1,
        not_isInf_of_finite hfl_c1, not_isInf_of_finite hfl_d1]
    have hzc : isZero64 c1 = false := by decide
    have hzd : isZero64 (⟨false, 1026, 0, by decide, by decide⟩ : BFloat64) = false := by decide
    simp only [Bool.or_self, Bool.and_self, Bool.false_eq_true, ↓reduceIte, hzc, hzd]
    have htr_d1 : (⟨false, 1026, 0, by decide, by decide⟩ : BFloat64).toRat =
        ((8 * 2 ^ 52 : Nat) : Rat) * pow2Rat (-52) := by
      have h1 := toRat_pos_normal 1026 0 (by decide) (by decide) (by decide) (by decide)
      rw [h1, show ((1026 : Nat) : Int) - 1075 = 3 + (-52) by omega, pow2Rat_add, pow2Rat_3_eq,
          ← Rat.mul_assoc, show (8 : Rat) = ((8 : Nat) : Rat) from rfl, ← Rat.natCast_mul]
    have hquot : c1.toRat / (⟨false, 1026, 0, by decide, by decide⟩ : BFloat64).toRat =
        ((7 : Nat) : Rat) / ((8 : Nat) : Rat) := by
      rw [htr_c1, htr_d1, Rat.div_def, Rat.inv_mul_rev, Rat.mul_assoc,
          ← Rat.mul_assoc (pow2Rat (-52)), Rat.mul_inv_cancel _ (pow2Rat_ne_zero (-52)), Rat.one_mul,
          Rat.natCast_mul, Rat.natCast_mul,
          Rat.inv_mul_rev, Rat.mul_assoc, ← Rat.mul_assoc ((2 ^ 52 : Nat) : Rat),
          Rat.mul_inv_cancel _ (Rat.ne_of_gt two_pow52_rat_pos), Rat.one_mul, ← Rat.div_def]
    rw [hquot]
    have hq_pos : (0 : Rat) < ((7 : Nat) : Rat) / ((8 : Nat) : Rat) :=
      Rat.mul_pos (Rat.natCast_pos.mpr (by decide)) (Rat.inv_pos.mpr (Rat.natCast_pos.mpr (by decide)))
    have hlo_b : pow2Rat (-1) ≤ ((7 : Nat) : Rat) / ((8 : Nat) : Rat) := by
      rw [pow2Rat_neg1_eq, Rat.div_def, Rat.one_mul, Rat.div_def]
      have hm : (2 : Rat)⁻¹ * ((8 : Nat) : Rat) ≤ ((7 : Nat) : Rat) := by
        rw [show ((8 : Nat) : Rat) = (2 : Rat) * (4 : Rat) from by rw [show (2 : Rat) = ((2 : Nat) : Rat) from rfl, show (4 : Rat) = ((4 : Nat) : Rat) from rfl, ← Rat.natCast_mul],
            ← Rat.mul_assoc, Rat.inv_mul_cancel (2 : Rat) (by decide), Rat.one_mul]
        exact Rat.natCast_le_natCast.mpr (by decide)
      have h1 := Rat.mul_le_mul_of_nonneg_right hm (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr (by decide : 0 < 8))))
      rw [Rat.mul_assoc, rat_inv_mul_cancel_nat (by decide : 0 < 8), Rat.mul_one] at h1
      exact h1
    have hhi_b : ((7 : Nat) : Rat) / ((8 : Nat) : Rat) < pow2Rat (-1 + 1) := by
      rw [show (-1 + 1 : Int) = 0 by omega, pow2Rat_0_eq, Rat.div_def]
      have h1 := Rat.mul_lt_mul_of_pos_right (Rat.natCast_lt_natCast.mpr (by decide : 7 < 8))
        (Rat.inv_pos.mpr (Rat.natCast_pos.mpr (by decide : 0 < 8)))
      rw [rat_inv_mul_cancel_nat (by decide : 0 < 8)] at h1
      exact h1
    have hsc : (((7 : Nat) : Rat) / ((8 : Nat) : Rat)) / pow2Rat (-1 - 52) = ((7 * 2 ^ 50 : Nat) : Rat) / ((1 : Nat) : Rat) := by
      rw [show (-1 - 52 : Int) = -53 by omega, pow2Rat_neg53_eq,
          Rat.div_def, rat_inv_one_div, show ((1 : Nat) : Rat) = 1 from rfl, rat_div_one,
          show (2 ^ 53 : Nat) = 8 * 2 ^ 50 by omega, Rat.natCast_mul, Rat.div_def,
          Rat.mul_assoc ((7 : Nat) : Rat),
          ← Rat.mul_assoc (((8 : Nat) : Rat)⁻¹),
          Rat.inv_mul_cancel _ (rat_nat_ne_zero (by decide : 0 < 8)), Rat.one_mul, ← Rat.natCast_mul]
    have hres : (if 2 * ((7 * 2 ^ 50) % 1) > 1 then (7 * 2 ^ 50) / 1 + 1
                 else if 2 * ((7 * 2 ^ 50) % 1) < 1 then (7 * 2 ^ 50) / 1
                 else if ((7 * 2 ^ 50) / 1) % 2 == 1 then (7 * 2 ^ 50) / 1 + 1
                 else (7 * 2 ^ 50) / 1) = 7 * 2 ^ 50 := by simp
    have hr := roundRatRNE64_pos_eq hq_pos hlo_b hhi_b (by decide : 0 < 1) hsc hres
      (by omega) (by omega) (by omega) (by omega)
    rw [hr]
    simp
  -- fBoostB64 p c2 = ⟨false, 1022, 3*2^50 - 1⟩ < fBoostB64 p c1
  have hfb2 : fBoostB64 p c2 = ⟨false, 1022, 3 * 2 ^ 50 - 1, by decide, by decide⟩ := by
    have hact : ¬ (c2 ≤ zero64 false) := by
      rw [BFloat64.toRat_le_iff_finite hfl_c2 (isFiniteNormal_zero false), htr_c2, toRat_zero]
      exact Rat.not_le.mpr (Rat.mul_pos (Rat.natCast_pos.mpr (by omega)) (pow2Rat_pos (-52)))
    unfold fBoostB64
    rw [if_neg hact, hmul_c2, hden2]
    change BFloat64.div c2 ⟨false, 1026, 1, by decide, by decide⟩ = _
    unfold BFloat64.div
    have hfl_d2 : (⟨false, 1026, 1, by decide, by decide⟩ : BFloat64).IsFiniteNormal := Or.inr ⟨by decide, by decide⟩
    rw [not_isNaN_of_finite hfl_c2, not_isNaN_of_finite hfl_d2,
        not_isInf_of_finite hfl_c2, not_isInf_of_finite hfl_d2]
    have hzc : isZero64 c2 = false := by decide
    have hzd : isZero64 (⟨false, 1026, 1, by decide, by decide⟩ : BFloat64) = false := by decide
    simp only [Bool.or_self, Bool.and_self, Bool.false_eq_true, ↓reduceIte, hzc, hzd]
    have htr_d2 : (⟨false, 1026, 1, by decide, by decide⟩ : BFloat64).toRat =
        ((8 * (2 ^ 52 + 1) : Nat) : Rat) * pow2Rat (-52) := by
      have h1 := toRat_pos_normal 1026 1 (by decide) (by decide) (by decide) (by decide)
      rw [h1, show ((1026 : Nat) : Int) - 1075 = 3 + (-52) by omega, pow2Rat_add, pow2Rat_3_eq,
          ← Rat.mul_assoc, show (8 : Rat) = ((8 : Nat) : Rat) from rfl, ← Rat.natCast_mul]
    have hquot : c2.toRat / (⟨false, 1026, 1, by decide, by decide⟩ : BFloat64).toRat =
        ((7 * 2 ^ 50 + 1 : Nat) : Rat) / ((2 * (2 ^ 52 + 1) : Nat) : Rat) := by
      rw [htr_c2, htr_d2, Rat.div_def, Rat.inv_mul_rev, Rat.mul_assoc,
          ← Rat.mul_assoc (pow2Rat (-52)), Rat.mul_inv_cancel _ (pow2Rat_ne_zero (-52)), Rat.one_mul,
          show (7 * 2 ^ 52 + 4 : Nat) = (7 * 2 ^ 50 + 1) * 4 by omega,
          show (8 * (2 ^ 52 + 1) : Nat) = (2 * (2 ^ 52 + 1)) * 4 by omega,
          Rat.natCast_mul, Rat.natCast_mul, Rat.inv_mul_rev, Rat.mul_assoc,
          ← Rat.mul_assoc ((4 : Nat) : Rat),
          rat_inv_mul_cancel_nat (by decide : 0 < 4), Rat.one_mul, ← Rat.div_def]
    rw [hquot]
    have hden_pos : (0 : Rat) < ((2 * (2 ^ 52 + 1) : Nat) : Rat) := Rat.natCast_pos.mpr (by omega)
    have hq_pos : (0 : Rat) < ((7 * 2 ^ 50 + 1 : Nat) : Rat) / ((2 * (2 ^ 52 + 1) : Nat) : Rat) :=
      Rat.mul_pos (Rat.natCast_pos.mpr (by omega)) (Rat.inv_pos.mpr hden_pos)
    have hlo_b : pow2Rat (-1) ≤ ((7 * 2 ^ 50 + 1 : Nat) : Rat) / ((2 * (2 ^ 52 + 1) : Nat) : Rat) := by
      rw [pow2Rat_neg1_eq, Rat.div_def, Rat.one_mul, Rat.div_def]
      have hmul : ((2 : Nat) : Rat)⁻¹ * ((2 * (2 ^ 52 + 1) : Nat) : Rat) ≤ ((7 * 2 ^ 50 + 1 : Nat) : Rat) := by
        rw [Rat.natCast_mul, ← Rat.mul_assoc,
            Rat.inv_mul_cancel _ (rat_nat_ne_zero (by decide : 0 < 2)), Rat.one_mul]
        exact Rat.natCast_le_natCast.mpr (by omega)
      have h1 := Rat.mul_le_mul_of_nonneg_right hmul (Rat.le_of_lt (Rat.inv_pos.mpr hden_pos))
      rw [Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt hden_pos), Rat.mul_one] at h1
      exact h1
    have hhi_b : ((7 * 2 ^ 50 + 1 : Nat) : Rat) / ((2 * (2 ^ 52 + 1) : Nat) : Rat) < pow2Rat (-1 + 1) := by
      rw [show (-1 + 1 : Int) = 0 by omega, pow2Rat_0_eq, Rat.div_def]
      have h1 := Rat.mul_lt_mul_of_pos_right
        (Rat.natCast_lt_natCast.mpr (by omega : 7 * 2 ^ 50 + 1 < 2 * (2 ^ 52 + 1)))
        (Rat.inv_pos.mpr hden_pos)
      rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt hden_pos)] at h1
      exact h1
    have hsc : (((7 * 2 ^ 50 + 1 : Nat) : Rat) / ((2 * (2 ^ 52 + 1) : Nat) : Rat)) / pow2Rat (-1 - 52) =
        (((7 * 2 ^ 50 + 1) * 2 ^ 52 : Nat) : Rat) / ((2 ^ 52 + 1 : Nat) : Rat) := by
      rw [show (-1 - 52 : Int) = -53 by omega, pow2Rat_neg53_eq,
          Rat.div_def, rat_inv_one_div, Rat.div_def,
          show (2 ^ 53 : Nat) = 2 * 2 ^ 52 by omega, Rat.natCast_mul,
          Rat.natCast_mul 2 (2 ^ 52), Rat.inv_mul_rev]
      rw [Rat.mul_assoc, Rat.mul_assoc,
          Rat.mul_comm ((2 : Nat) : Rat) ((2 ^ 52 : Nat) : Rat),
          Rat.mul_comm ((2 ^ 52 : Nat) : Rat) ((2 : Nat) : Rat),
          ← Rat.mul_assoc (((2 : Nat) : Rat)⁻¹) ((2 : Nat) : Rat) ((2 ^ 52 : Nat) : Rat)]
      rw [Rat.inv_mul_cancel _ (rat_nat_ne_zero (by decide : 0 < 2)), Rat.one_mul,
          Rat.mul_comm ((2 ^ 52 + 1 : Nat) : Rat)⁻¹, ← Rat.mul_assoc, ← Rat.natCast_mul, ← Rat.div_def]
    have hres : (if 2 * (((7 * 2 ^ 50 + 1) * 2 ^ 52) % (2 ^ 52 + 1)) > (2 ^ 52 + 1)
                 then ((7 * 2 ^ 50 + 1) * 2 ^ 52) / (2 ^ 52 + 1) + 1
                 else if 2 * (((7 * 2 ^ 50 + 1) * 2 ^ 52) % (2 ^ 52 + 1)) < (2 ^ 52 + 1)
                 then ((7 * 2 ^ 50 + 1) * 2 ^ 52) / (2 ^ 52 + 1)
                 else if (((7 * 2 ^ 50 + 1) * 2 ^ 52) / (2 ^ 52 + 1)) % 2 == 1
                 then ((7 * 2 ^ 50 + 1) * 2 ^ 52) / (2 ^ 52 + 1) + 1
                 else ((7 * 2 ^ 50 + 1) * 2 ^ 52) / (2 ^ 52 + 1)) = 7 * 2 ^ 50 - 1 := by
      have hdecomp : (7 * 2 ^ 50 + 1) * 2 ^ 52 = (2 ^ 52 + 1) * (7 * 2 ^ 50 - 1) + (2 ^ 50 + 1) := by
        omega
      have hrem_lt : 2 ^ 50 + 1 < 2 ^ 52 + 1 := by omega
      have hq : ((7 * 2 ^ 50 + 1) * 2 ^ 52) / (2 ^ 52 + 1) = 7 * 2 ^ 50 - 1 := by
        rw [hdecomp, Nat.mul_add_div (by omega : 0 < 2 ^ 52 + 1), Nat.div_eq_of_lt hrem_lt, Nat.add_zero]
      have hm : ((7 * 2 ^ 50 + 1) * 2 ^ 52) % (2 ^ 52 + 1) = 2 ^ 50 + 1 := by
        rw [hdecomp, Nat.mul_add_mod, Nat.mod_eq_of_lt hrem_lt]
      rw [hq, hm]
      have hngt : ¬ (2 * (2 ^ 50 + 1) > 2 ^ 52 + 1) := by omega
      have hlt  : 2 * (2 ^ 50 + 1) < 2 ^ 52 + 1 := by omega
      rw [if_neg hngt, if_pos hlt]
    have hr := roundRatRNE64_pos_eq hq_pos hlo_b hhi_b (by omega : 0 < 2 ^ 52 + 1) hsc hres
      (by omega) (by omega) (by omega) (by omega)
    rw [hr]
    simp
  refine ⟨p, c1, c2, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [BFloat64.toRat_le_iff_finite (isFiniteNormal_zero false) hfl_c1, toRat_zero, htr_c1]
    exact Rat.mul_nonneg Rat.natCast_nonneg (pow2Rat_nonneg _)
  · intro heq; have := congrArg BFloat64.exp heq; simp [c1, zero64] at this
  · rw [BFloat64.toRat_le_iff_finite hfl_c1 hfl_c2, htr_c1, htr_c2]
    exact rat_le_of_mul_pow2_le (by omega)
  · intro heq; have := congrArg BFloat64.frac heq; simp [c1, c2] at this
  · rw [hfb1, hfb2]
    have hfl1 : (⟨false, 1022, 3 * 2 ^ 50, by decide, by decide⟩ : BFloat64).IsFiniteNormal := Or.inr ⟨by decide, by decide⟩
    have hfl2 : (⟨false, 1022, 3 * 2 ^ 50 - 1, by decide, by decide⟩ : BFloat64).IsFiniteNormal := Or.inr ⟨by decide, by decide⟩
    rw [BFloat64.toRat_le_iff_finite hfl2 hfl1,
        toRat_pos_normal 1022 (3 * 2 ^ 50 - 1) (by decide) (by decide) (by decide) (by decide),
        toRat_pos_normal 1022 (3 * 2 ^ 50) (by decide) (by decide) (by decide) (by decide)]
    exact rat_le_of_mul_pow2_le (by omega)
  · rw [hfb1, hfb2]
    intro heq
    have := congrArg BFloat64.frac heq
    simp at this

end Sounio.TacrolimusDDI
