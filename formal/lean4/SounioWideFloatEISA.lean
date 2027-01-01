-- formal/lean4/SounioWideFloatEISA.lean
import SounioIEEE754Spec
import SounioTacrolimusDDI

/-!
# Sounio.WideFloatEISA — IEEE-754 Binary128/Binary256 RNE, Tacrolimus DDI,
# Rump (1988) Threshold, and EISA `(val, err, u)` Soundness (Zero Axioms)

Mathlib-free, `0` custom axioms, `0 sorry`, `0 native_decide`.

Proves constructively:
  1. `BFloat128` (`prec = 113`, `u = 2⁻¹¹³`) and `BFloat256` (`prec = 237`,
     `u = 2⁻²³⁷`) bit-level formats, exact rational denotations `toRat`,
     constructive RNE rounding `roundRatRNE128` / `roundRatRNE256`, and
     Higham §2.1 relative error bounds (`roundRatRNE128_rel_bound`,
     `roundRatRNE256_rel_bound`).
  2. Exact resolution of both constructive `BFloat64` counterexamples from
     `SounioTacrolimusDDI.lean`:
       * `addB128_preserves_b64_collapsed_width` and
         `addB256_preserves_b64_collapsed_width` preserve exact width `2⁻⁵² > 0`
         on `(1, 1 + 2⁻⁵², 1 + 3·2⁻⁵²)` where `BFloat64` collapsed to `0`.
       * `fBoostB128_strict_monotone_on_b64_counterexample` and
         `fBoostB256_strict_monotone_on_b64_counterexample` preserve strict
         monotonicity `fBoost(c1) < fBoost(c2)` on `(1, 1 + 4·2⁻⁵², 7, 7 + 4·2⁻⁵²)`
         where `BFloat64` reversed order.
  3. Rump (1988) exact rational identity (`rump1988_exact_value = -54767 / 66192 < 0`)
     and precision threshold (`2¹²² < (11/2)·33096⁸ < 2¹²³`, exceeding `binary128`
     while fitting inside `binary256` with 114 bits of headroom).
  4. EISA triad `(val, err, u)` outer-bracket soundness, additive propagation
     soundness, and structural non-conflation theorem
     (`eisa_conflation_destroys_regime_identifiability`).
-/

namespace Sounio.WideFloatEISA

open Sounio.IEEE754

-- ============================================================================
-- §0. Shared Rational Helpers (self-contained, zero axioms)
-- ============================================================================

private theorem rat_zero_sub (q : Rat) : 0 - q = -q := by
  rw [Rat.sub_eq_add_neg, Rat.zero_add]

private theorem rat_neg_pos {q : Rat} : 0 < -q ↔ q < 0 := by
  rw [← Rat.neg_lt_neg_iff, Rat.neg_zero, Rat.neg_neg]

private theorem rat_lt_of_lt_of_le {a b c : Rat} (hab : a < b) (hbc : b ≤ c) : a < c :=
  Rat.lt_of_le_of_ne (Rat.le_trans (Rat.le_of_lt hab) hbc) (fun h => Rat.not_le.mpr hab (h ▸ hbc))

private theorem rat_lt_of_le_of_lt {a b c : Rat} (hab : a ≤ b) (hbc : b < c) : a < c :=
  Rat.lt_of_le_of_ne (Rat.le_trans hab (Rat.le_of_lt hbc)) (fun h => Rat.not_le.mpr hbc (h ▸ hab))

private theorem rat_lt_trans {a b c : Rat} (hab : a < b) (hbc : b < c) : a < c :=
  rat_lt_of_lt_of_le hab (Rat.le_of_lt hbc)

private theorem rat_add_le_add {a b c d : Rat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  Rat.le_trans ((Rat.add_le_add_right (c := c)).mpr h1) ((Rat.add_le_add_left (c := b)).mpr h2)

private theorem rat_mul_sub (a b c : Rat) : a * (b - c) = a * b - a * c := by
  rw [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg, ← Rat.sub_eq_add_neg]

private theorem rat_sub_mul (a b c : Rat) : (a - b) * c = a * c - b * c := by
  rw [Rat.sub_eq_add_neg, Rat.add_mul, Rat.neg_mul, ← Rat.sub_eq_add_neg]

private theorem rat_one_add_one : (1 : Rat) + 1 = 2 := by
  rw [← Rat.intCast_one, ← Rat.intCast_add]; rfl

private theorem rat_one_add_three : (1 : Rat) + 3 = 4 := by
  change ((1 : Int) : Rat) + ((3 : Int) : Rat) = ((4 : Int) : Rat)
  rw [← Rat.intCast_add]; rfl

private theorem rat_seven_add_one : (7 : Rat) + 1 = 8 := by
  change ((7 : Int) : Rat) + ((1 : Int) : Rat) = ((8 : Int) : Rat)
  rw [← Rat.intCast_add]; rfl

private theorem rat_eight_add_one : (8 : Rat) + 1 = 9 := by
  change ((8 : Int) : Rat) + ((1 : Int) : Rat) = ((9 : Int) : Rat)
  rw [← Rat.intCast_add]; rfl

private theorem rat_seven_mul_two : (7 : Rat) * 2 = 14 := by
  change ((7 : Int) : Rat) * ((2 : Int) : Rat) = ((14 : Int) : Rat)
  rw [← Rat.intCast_mul]; rfl

private theorem rat_seven_add_eight : (7 : Rat) + 8 = 15 := by
  change ((7 : Int) : Rat) + ((8 : Int) : Rat) = ((15 : Int) : Rat)
  rw [← Rat.intCast_add]; rfl

private theorem rat_fourteen_add_one : (14 : Rat) + 1 = 15 := by
  change ((14 : Int) : Rat) + ((1 : Int) : Rat) = ((15 : Int) : Rat)
  rw [← Rat.intCast_add]; rfl

private theorem rat_zero_lt_nat {n : Nat} (h : 0 < n) : (0 : Rat) < (n : Rat) :=
  Rat.natCast_pos.mpr h

private theorem rat_nat_ne_zero {n : Nat} (h : 0 < n) : (n : Rat) ≠ 0 :=
  Rat.ne_of_gt (rat_zero_lt_nat h)

private theorem natCast_two_pow_pos (n : Nat) : (0 : Rat) < ((2 ^ n : Nat) : Rat) :=
  Rat.natCast_pos.mpr (Nat.two_pow_pos n)

private theorem rat_div_le_div_iff_mul_le {a b c d : Rat} (hb : 0 < b) (hd : 0 < d) :
    a / b ≤ c / d ↔ a * d ≤ c * b := by
  have hbne : b ≠ 0 := Rat.ne_of_gt hb
  have hdne : d ≠ 0 := Rat.ne_of_gt hd
  constructor
  · intro h
    have h1 := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.mul_pos hb hd))
    have hl : (a / b) * (b * d) = a * d := by rw [← Rat.mul_assoc, Rat.div_mul_cancel hbne]
    have hr : (c / d) * (b * d) = c * b := by rw [Rat.mul_comm b d, ← Rat.mul_assoc, Rat.div_mul_cancel hdne]
    rw [hl, hr] at h1; exact h1
  · intro h
    have h1 := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.mul_pos (Rat.inv_pos.mpr hb) (Rat.inv_pos.mpr hd)))
    have hl : (a * d) * (b⁻¹ * d⁻¹) = a / b := by
      rw [Rat.mul_comm b⁻¹ d⁻¹, ← Rat.mul_assoc, Rat.mul_assoc a d d⁻¹, Rat.mul_inv_cancel _ hdne, Rat.mul_one, ← Rat.div_def]
    have hr : (c * b) * (b⁻¹ * d⁻¹) = c / d := by
      rw [← Rat.mul_assoc (c * b) b⁻¹ d⁻¹, Rat.mul_assoc c b b⁻¹, Rat.mul_inv_cancel _ hbne, Rat.mul_one, ← Rat.div_def]
    rw [hl, hr] at h1; exact h1

private theorem rat_div_lt_div_iff_mul_lt {a b c d : Rat} (hb : 0 < b) (hd : 0 < d) :
    a / b < c / d ↔ a * d < c * b := by
  have hbne : b ≠ 0 := Rat.ne_of_gt hb
  have hdne : d ≠ 0 := Rat.ne_of_gt hd
  constructor
  · intro h
    have h1 := Rat.mul_lt_mul_of_pos_right h (Rat.mul_pos hb hd)
    have hl : (a / b) * (b * d) = a * d := by rw [← Rat.mul_assoc, Rat.div_mul_cancel hbne]
    have hr : (c / d) * (b * d) = c * b := by rw [Rat.mul_comm b d, ← Rat.mul_assoc, Rat.div_mul_cancel hdne]
    rw [hl, hr] at h1; exact h1
  · intro h
    have h1 := Rat.mul_lt_mul_of_pos_right h (Rat.mul_pos (Rat.inv_pos.mpr hb) (Rat.inv_pos.mpr hd))
    have hl : (a * d) * (b⁻¹ * d⁻¹) = a / b := by
      rw [Rat.mul_comm b⁻¹ d⁻¹, ← Rat.mul_assoc, Rat.mul_assoc a d d⁻¹, Rat.mul_inv_cancel _ hdne, Rat.mul_one, ← Rat.div_def]
    have hr : (c * b) * (b⁻¹ * d⁻¹) = c / d := by
      rw [← Rat.mul_assoc (c * b) b⁻¹ d⁻¹, Rat.mul_assoc c b b⁻¹, Rat.mul_inv_cancel _ hbne, Rat.mul_one, ← Rat.div_def]
    rw [hl, hr] at h1; exact h1

private theorem two_pow_eq_pow2Rat (n : Nat) : ((2 ^ n : Nat) : Rat) = pow2Rat (n : Int) := by
  unfold pow2Rat
  rw [if_pos (by omega)]
  rfl

private theorem pow2Rat_0_eq : pow2Rat 0 = 1 := by
  unfold pow2Rat; rw [if_pos (by omega)]; rfl

private theorem pow2Rat_1_eq : pow2Rat 1 = 2 := by
  unfold pow2Rat; rw [if_pos (by omega)]; rfl

private theorem pow2Rat_6_eq : pow2Rat 6 = 64 := by
  unfold pow2Rat; rw [if_pos (by omega)]; rfl

private theorem pow2Rat_7_eq : pow2Rat 7 = 128 := by
  unfold pow2Rat; rw [if_pos (by omega)]; rfl

private theorem half_eq_pow2 : (1 / 2 : Rat) = pow2Rat (-1) := by
  unfold pow2Rat
  rw [if_neg (by omega)]
  rfl

private theorem pow2Rat_neg_eq_inv_nat (n : Nat) :
    pow2Rat (-(n : Int)) = (1 : Rat) / ((2 ^ n : Nat) : Rat) := by
  cases n with
  | zero =>
    change pow2Rat 0 = (1 : Rat) / (1 : Rat)
    rw [pow2Rat_0_eq, Rat.div_def, show ((1 : Rat)⁻¹) = 1 from by
      rw [← Rat.one_mul (1⁻¹), Rat.mul_inv_cancel 1 (by decide)], Rat.mul_one]
  | succ k =>
    unfold pow2Rat
    rw [if_neg (by omega)]
    rfl

private theorem two_pow_rat_eq_nat (n : Nat) : (2 : Rat) ^ n = ((2 ^ n : Nat) : Rat) := by
  induction n with
  | zero => rfl
  | succ k ih => rw [Rat.pow_succ, ih, Nat.pow_succ, Rat.natCast_mul]; rfl

private theorem rat_abs_sub_le_iff {a b d : Rat} :
    rat_abs (a - b) ≤ d ↔ b - d ≤ a ∧ a ≤ b + d := by
  unfold rat_abs
  by_cases h : 0 ≤ a - b
  · rw [if_pos h]
    constructor
    · intro hle
      constructor
      · have hba : b ≤ a := by
          have s := (Rat.add_le_add_right (c := b)).mpr h
          rw [Rat.zero_add, Rat.sub_eq_add_neg, Rat.add_assoc, Rat.neg_add_cancel, Rat.add_zero] at s
          exact s
        have hd_nn : 0 ≤ d := Rat.le_trans h hle
        have hnd : -d ≤ 0 := by
          have t := (Rat.neg_le_neg_iff).mpr hd_nn; rwa [Rat.neg_zero] at t
        have s := (Rat.add_le_add_left (c := b)).mpr hnd
        rw [Rat.add_zero, ← Rat.sub_eq_add_neg] at s
        exact Rat.le_trans s hba
      · have s := (Rat.add_le_add_right (c := b)).mpr hle
        rw [Rat.sub_eq_add_neg, Rat.add_assoc, Rat.neg_add_cancel, Rat.add_zero, Rat.add_comm] at s
        exact s
    · intro ⟨_, hi⟩
      have s := (Rat.add_le_add_right (c := -b)).mpr hi
      rw [← Rat.sub_eq_add_neg, Rat.add_assoc, Rat.add_comm d (-b), ← Rat.add_assoc,
          Rat.add_neg_cancel, Rat.zero_add] at s
      exact s
  · rw [if_neg h, rat_zero_sub, Rat.neg_sub]
    have hlt : a - b < 0 := Rat.not_le.mp h
    have hba_pos : 0 < b - a := by
      have t := rat_neg_pos.mpr hlt
      rwa [Rat.neg_sub] at t
    constructor
    · intro hle
      constructor
      · have s := (Rat.add_le_add_right (c := a - d)).mpr hle
        have hl : b - a + (a - d) = b - d := by
          rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg,
              Rat.add_assoc, ← Rat.add_assoc (-a) a (-d), Rat.neg_add_cancel, Rat.zero_add]
        have hr : d + (a - d) = a := by
          rw [Rat.sub_eq_add_neg, Rat.add_comm a (-d), ← Rat.add_assoc, Rat.add_neg_cancel, Rat.zero_add]
        rwa [hl, hr] at s
      · have hab : a ≤ b := by
          have s := (Rat.add_le_add_right (c := b)).mpr (Rat.le_of_lt hlt)
          rw [Rat.zero_add, Rat.sub_eq_add_neg, Rat.add_assoc, Rat.neg_add_cancel, Rat.add_zero] at s
          exact s
        have hd_nn : 0 ≤ d := Rat.le_trans (Rat.le_of_lt hba_pos) hle
        have s := (Rat.add_le_add_left (c := b)).mpr hd_nn
        rw [Rat.add_zero] at s
        exact Rat.le_trans hab s
    · intro ⟨hlo, _⟩
      have s := (Rat.add_le_add_right (c := d - a)).mpr hlo
      have hl : b - d + (d - a) = b - a := by
        rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg,
            Rat.add_assoc, ← Rat.add_assoc (-d) d (-a), Rat.neg_add_cancel, Rat.zero_add]
      have hr : a + (d - a) = d := by
        rw [Rat.sub_eq_add_neg, Rat.add_comm d (-a), ← Rat.add_assoc, Rat.add_neg_cancel, Rat.zero_add]
      rwa [hl, hr] at s

private theorem rat_abs_triangle (x y : Rat) :
    rat_abs (x + y) ≤ rat_abs x + rat_abs y := by
  have h1 : -rat_abs x ≤ x ∧ x ≤ rat_abs x := by
    have hz : rat_abs (x - 0) ≤ rat_abs x := by
      rw [Rat.sub_eq_add_neg, Rat.neg_zero, Rat.add_zero]
      exact Rat.le_refl
    have h := (rat_abs_sub_le_iff (a := x) (b := 0) (d := rat_abs x)).mp hz
    rwa [rat_zero_sub, Rat.zero_add] at h
  have h2 : -rat_abs y ≤ y ∧ y ≤ rat_abs y := by
    have hz : rat_abs (y - 0) ≤ rat_abs y := by
      rw [Rat.sub_eq_add_neg, Rat.neg_zero, Rat.add_zero]
      exact Rat.le_refl
    have h := (rat_abs_sub_le_iff (a := y) (b := 0) (d := rat_abs y)).mp hz
    rwa [rat_zero_sub, Rat.zero_add] at h
  have hgoal : rat_abs ((x + y) - 0) ≤ rat_abs x + rat_abs y :=
    (rat_abs_sub_le_iff (a := x + y) (b := 0) (d := rat_abs x + rat_abs y)).mpr (by
      rw [rat_zero_sub, Rat.zero_add, Rat.neg_add]
      exact ⟨rat_add_le_add h1.1 h2.1, rat_add_le_add h1.2 h2.2⟩)
  rwa [Rat.sub_eq_add_neg, Rat.neg_zero, Rat.add_zero] at hgoal

private theorem roundUnitRNE_bounds_prec {p : Nat} {scaled : Rat}
    (hlo : ((2 ^ (p - 1) : Nat) : Rat) ≤ scaled) (hhi : scaled < ((2 ^ p : Nat) : Rat)) :
    2 ^ (p - 1) ≤ roundUnitRNE scaled ∧ roundUnitRNE scaled ≤ 2 ^ p := by
  have hpos : 0 < scaled := rat_lt_of_lt_of_le (natCast_two_pow_pos (p - 1)) hlo
  have hnum_pos : 0 < scaled.num := by
    have hlt := (Rat.lt_iff 0 scaled).mp hpos
    simpa [Int.mul_one, Int.zero_mul] using hlt
  have hna : (scaled.num.natAbs : Int) = scaled.num := Int.natAbs_of_nonneg (Int.le_of_lt hnum_pos)
  have hrepr : scaled = ((scaled.num.natAbs : Nat) : Rat) / ((scaled.den : Nat) : Rat) := by
    have hn : Rat.divInt (scaled.num.natAbs : Int) 1 = ((scaled.num.natAbs : Nat) : Rat) := by
      have h := Rat.num_divInt_den ((scaled.num.natAbs : Nat) : Rat)
      rw [Rat.num_natCast, Rat.den_natCast] at h; exact h
    have hd : Rat.divInt (scaled.den : Int) 1 = ((scaled.den : Nat) : Rat) := by
      have h := Rat.num_divInt_den ((scaled.den : Nat) : Rat)
      rw [Rat.num_natCast, Rat.den_natCast] at h; exact h
    rw [Rat.div_def, ← hn, ← hd, Rat.inv_divInt, Rat.divInt_mul_divInt, Int.mul_one, Int.one_mul,
        hna, Rat.num_divInt_den]
  have hdpos : (0 : Rat) < ((scaled.den : Nat) : Rat) := Rat.natCast_pos.mpr (Nat.pos_of_ne_zero scaled.den_nz)
  rw [hrepr] at hlo hhi
  have hnat_lo : 2 ^ (p - 1) * scaled.den ≤ scaled.num.natAbs := by
    have h1 := Rat.mul_le_mul_of_nonneg_right hlo (Rat.le_of_lt hdpos)
    rw [Rat.div_mul_cancel (Rat.ne_of_gt hdpos), ← Rat.natCast_mul] at h1
    exact Rat.natCast_le_natCast.mp h1
  have hnat_hi : scaled.num.natAbs < 2 ^ p * scaled.den := by
    have h1 := Rat.mul_lt_mul_of_pos_right hhi hdpos
    rw [Rat.div_mul_cancel (Rat.ne_of_gt hdpos), ← Rat.natCast_mul] at h1
    exact Rat.natCast_lt_natCast.mp h1
  have hm0_lo : 2 ^ (p - 1) ≤ scaled.num.natAbs / scaled.den :=
    Nat.le_div_iff_mul_le (Nat.pos_of_ne_zero scaled.den_nz) |>.mpr hnat_lo
  have hm0_hi : scaled.num.natAbs / scaled.den < 2 ^ p :=
    Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hnat_hi)
  unfold roundUnitRNE
  dsimp only
  split
  · omega
  · split <;> (try split) <;> omega

private theorem roundUnitRNE_exact_nat (m : Nat) :
    roundUnitRNE (m : Rat) = m := by
  unfold roundUnitRNE
  dsimp only
  have hn : (m : Rat).num.natAbs = m := by
    rw [Rat.num_natCast]; exact Int.natAbs_natCast m
  have hd : (m : Rat).den = 1 := Rat.den_natCast m
  rw [hn, hd, Nat.div_one, Nat.mod_one, Nat.mul_zero]
  simp

-- ============================================================================
-- §1. Generic IEEE-754 Normal RNE Precision Relative Error Bound
-- ============================================================================

private theorem round_normal_rel_bound {p : Nat} (hp : 1 ≤ p) {q : Rat} (hq0 : q ≠ 0) :
    let e := binadeExp (rat_abs q)
    let sh : Int := e - ((p - 1 : Nat) : Int)
    let scaled := rat_abs q / pow2Rat sh
    let rval := (if q < 0 then -1 else 1) * ((roundUnitRNE scaled : Nat) : Rat) * pow2Rat sh
    rat_abs (rval - q) ≤ pow2Rat (-(p : Int)) * rat_abs q := by
  dsimp only
  let e := binadeExp (rat_abs q)
  let sh : Int := e - ((p - 1 : Nat) : Int)
  let scaled := rat_abs q / pow2Rat sh
  have hrpos : 0 < rat_abs q := by
    unfold rat_abs
    split <;> rename_i hle
    · exact Rat.lt_of_le_of_ne hle (Ne.symm hq0)
    · rw [rat_zero_sub]; exact rat_neg_pos.mpr (Rat.not_le.mp hle)
  have hb : pow2Rat e ≤ rat_abs q ∧ rat_abs q < pow2Rat (e + 1) := binadeExp_bounds hrpos
  have hpow_g : (0 : Rat) < pow2Rat sh := pow2Rat_pos sh
  have hsc_lo : ((2 ^ (p - 1) : Nat) : Rat) ≤ scaled := by
    change ((2 ^ (p - 1) : Nat) : Rat) ≤ rat_abs q / pow2Rat sh
    rw [two_pow_eq_pow2Rat (p - 1), show ((p - 1 : Nat) : Int) = e - sh by dsimp [sh]; omega, ← pow2Rat_div_eq]
    exact (rat_div_le_div_iff_mul_le hpow_g hpow_g).mpr (Rat.mul_le_mul_of_nonneg_right hb.1 (Rat.le_of_lt hpow_g))
  have hsc_pos : 0 < scaled := rat_lt_of_lt_of_le (natCast_two_pow_pos (p - 1)) hsc_lo
  have hhalf : rat_abs ((roundUnitRNE scaled : Rat) - scaled) ≤ (1 / 2 : Rat) :=
    roundUnitRNE_half hsc_pos
  have hsign_q : q = (if q < 0 then -1 else 1) * rat_abs q := by
    by_cases hqn : q < 0
    · rw [if_pos hqn, rat_abs_eq_neg hqn, Rat.neg_mul, Rat.one_mul, Rat.neg_neg]
    · rw [if_neg hqn, rat_abs_of_nonneg (Rat.not_lt.mp hqn), Rat.one_mul]
  have hqs : rat_abs q = scaled * pow2Rat sh :=
    (Rat.div_mul_cancel (pow2Rat_ne_zero sh)).symm
  have hdiff : (if q < 0 then -1 else 1) * ((roundUnitRNE scaled : Nat) : Rat) * pow2Rat sh - q =
      (if q < 0 then -1 else 1) * (((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat sh := by
    by_cases hqn : q < 0
    · rw [if_pos hqn] at hsign_q ⊢
      have hq_eq : q = -1 * (scaled * pow2Rat sh) := by rw [hsign_q, hqs]
      rw [hq_eq]
      simp [rat_sub_mul, rat_mul_sub]
      rw [Rat.mul_assoc (-1 : Rat) scaled (pow2Rat sh)]
    · rw [if_neg hqn] at hsign_q ⊢
      have hq_eq : q = 1 * (scaled * pow2Rat sh) := by rw [hsign_q, hqs]
      rw [hq_eq]
      simp [rat_sub_mul, rat_mul_sub]
  have hpull : ∀ d : Rat, rat_abs (d * pow2Rat sh) = rat_abs d * pow2Rat sh := by
    intro d
    unfold rat_abs
    by_cases hd : 0 ≤ d
    · rw [if_pos hd, if_pos (Rat.mul_nonneg hd (Rat.le_of_lt hpow_g))]
    · have hnm : ¬ (0 ≤ d * pow2Rat sh) := by
        intro hh
        have h1 := Rat.mul_nonneg hh (Rat.le_of_lt (Rat.inv_pos.mpr hpow_g))
        rw [Rat.mul_assoc, Rat.mul_inv_cancel _ (pow2Rat_ne_zero sh), Rat.mul_one] at h1
        exact hd h1
      rw [if_neg hd, if_neg hnm, rat_zero_sub, rat_zero_sub, Rat.neg_mul]
  have habs_s : rat_abs ((if q < 0 then -1 else 1) * ((roundUnitRNE scaled : Nat) : Rat) * pow2Rat sh - q) =
      rat_abs (((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat sh := by
    rw [hdiff]
    by_cases hqn : q < 0
    · rw [if_pos hqn, show (-1 : Rat) * (((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat sh =
          -((((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat sh) by
            rw [Rat.neg_mul, Rat.one_mul, Rat.neg_mul], rat_abs_neg, hpull]
    · rw [if_neg hqn, Rat.one_mul, hpull]
  change rat_abs ((if q < 0 then -1 else 1) * ((roundUnitRNE scaled : Nat) : Rat) * pow2Rat sh - q) ≤
      pow2Rat (-(p : Int)) * rat_abs q
  rw [habs_s]
  have hstep : rat_abs (((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat sh ≤
      (1 / 2 : Rat) * pow2Rat sh :=
    Rat.mul_le_mul_of_nonneg_right hhalf (Rat.le_of_lt hpow_g)
  have hhalf_pow : (1 / 2 : Rat) * pow2Rat sh = pow2Rat (-(p : Int)) * pow2Rat e := by
    rw [half_eq_pow2, ← pow2Rat_add, ← pow2Rat_add]
    exact congrArg pow2Rat (by dsimp [sh]; omega)
  exact Rat.le_trans hstep (by
    rw [hhalf_pow]
    exact Rat.mul_le_mul_of_nonneg_left hb.1 (pow2Rat_nonneg _))

-- ============================================================================
-- §2. IEEE-754 Binary128 (`BFloat128`, prec = 113, u = 2⁻¹¹³)
-- ============================================================================

def unit_roundoff_128 : Rat := 1 / (2 ^ (113 : Nat) : Rat)

private theorem unit_roundoff_128_eq_pow2 : unit_roundoff_128 = pow2Rat (-113) := by
  unfold unit_roundoff_128
  rw [two_pow_rat_eq_nat 113, ← pow2Rat_neg_eq_inv_nat 113]
  rfl

structure BFloat128 where
  sign   : Bool
  exp    : Nat
  frac   : Nat
  h_exp  : exp < 32768
  h_frac : frac < 2 ^ 112
  deriving DecidableEq, Repr

def zero128 (neg : Bool) : BFloat128 := ⟨neg, 0, 0, by decide, Nat.two_pow_pos 112⟩
def posInf128 : BFloat128 := ⟨false, 32767, 0, by decide, Nat.two_pow_pos 112⟩
def negInf128 : BFloat128 := ⟨true, 32767, 0, by decide, Nat.two_pow_pos 112⟩
def qNaN128 : BFloat128 :=
  ⟨false, 32767, 2 ^ 111, by decide, Nat.pow_lt_pow_right (by decide : 1 < 2) (by decide : 111 < 112)⟩

private theorem sub_two_pow_lt {m p : Nat} (h : m < 2 ^ (p + 1)) : m - 2 ^ p < 2 ^ p := by
  by_cases hle : 2 ^ p ≤ m
  · rw [Nat.pow_succ, Nat.mul_two] at h
    exact Nat.sub_lt_left_of_lt_add hle h
  · rw [Nat.sub_eq_zero_of_le (Nat.le_of_not_le hle)]
    exact Nat.two_pow_pos p

def BFloat128.IsFiniteNormal (x : BFloat128) : Prop :=
  (x.exp = 0 ∧ x.frac = 0) ∨ (1 ≤ x.exp ∧ x.exp ≤ 32766)

private theorem not_isFiniteNormal_posInf128 : ¬ posInf128.IsFiniteNormal := by
  rintro (⟨h, _⟩ | ⟨_, h⟩)
  · exact absurd h (by decide : (32767 : Nat) ≠ 0)
  · exact Nat.lt_irrefl 32766 (Nat.lt_of_lt_of_le (by decide : 32766 < 32767) h)

private theorem not_isFiniteNormal_negInf128 : ¬ negInf128.IsFiniteNormal := by
  rintro (⟨h, _⟩ | ⟨_, h⟩)
  · exact absurd h (by decide : (32767 : Nat) ≠ 0)
  · exact Nat.lt_irrefl 32766 (Nat.lt_of_lt_of_le (by decide : 32766 < 32767) h)

def BFloat128.toRat (x : BFloat128) : Rat :=
  if x.exp == 32767 then 0
  else if x.exp == 0 then
    if x.frac == 0 then 0
    else (if x.sign then -1 else 1) * (x.frac : Rat) * pow2Rat (-16494)
  else
    (if x.sign then -1 else 1) * ((2 ^ 112 + x.frac : Nat) : Rat) * pow2Rat ((x.exp : Int) - 16495)

private theorem toRat128_normal (x : BFloat128) (h1 : x.exp ≠ 32767) (h2 : x.exp ≠ 0) :
    x.toRat = (if x.sign then -1 else 1) * ((2 ^ 112 + x.frac : Nat) : Rat) * pow2Rat ((x.exp : Int) - 16495) := by
  unfold BFloat128.toRat
  rw [beq_false_of_ne h1, beq_false_of_ne h2]; rfl

def roundPosNormal128 (neg : Bool) (r : Rat) : BFloat128 :=
  let e := binadeExp r
  if e > 16383 then (if neg then negInf128 else posInf128)
  else if e < -16382 then
    let m := roundUnitRNE (r / pow2Rat (-16494))
    if h : m < 2 ^ 112 then ⟨neg, 0, m, by decide, h⟩
    else ⟨neg, 1, 0, by decide, Nat.two_pow_pos 112⟩
  else
    let m := roundUnitRNE (r / pow2Rat (e - 112))
    if hm : m < 2 ^ 113 then
      if he1 : 1 ≤ e + 16383 then
        if he2 : e + 16383 ≤ 32766 then
          ⟨neg, (e + 16383).toNat, m - 2 ^ 112, by omega, sub_two_pow_lt (p := 112) hm⟩
        else (if neg then negInf128 else posInf128)
      else (if neg then negInf128 else posInf128)
    else
      if he2 : e + 16384 ≤ 32766 then
        ⟨neg, (e + 16384).toNat, 0, by omega, Nat.two_pow_pos 112⟩
      else (if neg then negInf128 else posInf128)

def roundRatRNE128 (q : Rat) : BFloat128 :=
  if q == 0 then zero128 false
  else roundPosNormal128 (q < 0) (rat_abs q)

def NormalRange128 (q : Rat) : Prop :=
  q = 0 ∨ pow2Rat (-16382) ≤ rat_abs q

theorem roundRatRNE128_rel_bound (q : Rat)
    (h_nu : NormalRange128 q)
    (h_fin : (roundRatRNE128 q).IsFiniteNormal) :
    rat_abs ((roundRatRNE128 q).toRat - q) ≤ unit_roundoff_128 * rat_abs q := by
  by_cases hq0 : q = 0
  · subst hq0
    simp [roundRatRNE128, zero128, BFloat128.toRat, rat_abs, Rat.sub_eq_add_neg, Rat.zero_add, Rat.neg_zero]
  · have hq0b : (q == 0) = false := beq_false_of_ne hq0
    have hrpos : 0 < rat_abs q := by
      unfold rat_abs
      split <;> rename_i hle
      · exact Rat.lt_of_le_of_ne hle (Ne.symm hq0)
      · rw [rat_zero_sub]; exact rat_neg_pos.mpr (Rat.not_le.mp hle)
    have hb := binadeExp_bounds hrpos
    let e := binadeExp (rat_abs q)
    have he_nu : -16382 ≤ e := by
      rcases h_nu with hz | hlo
      · exact absurd hz hq0
      · have hlt := rat_lt_of_le_of_lt hlo hb.2
        by_cases hn : -16382 ≤ e
        · exact hn
        · exfalso; exact Rat.not_le.mpr hlt (pow2Rat_le_of_le (by omega))
    have hnot_uf : ¬ (e < -16382) := by omega
    have hrr : roundRatRNE128 q = roundPosNormal128 (q < 0) (rat_abs q) := by
      unfold roundRatRNE128; rw [hq0b]; exact if_neg Bool.noConfusion
    rw [hrr] at h_fin ⊢
    by_cases he_ov : e > 16383
    · exfalso; unfold roundPosNormal128 at h_fin; dsimp only at h_fin; rw [if_pos he_ov] at h_fin
      by_cases hqn : q < 0
      · simp only [hqn, decide_true, ↓reduceIte] at h_fin; exact not_isFiniteNormal_negInf128 h_fin
      · simp only [hqn, decide_false, Bool.false_eq_true, ↓reduceIte] at h_fin; exact not_isFiniteNormal_posInf128 h_fin
    · let scaled := rat_abs q / pow2Rat (e - 112)
      have hpow_g : (0 : Rat) < pow2Rat (e - 112) := pow2Rat_pos _
      have hsc_lo : ((2 ^ 112 : Nat) : Rat) ≤ scaled := by
        change ((2 ^ 112 : Nat) : Rat) ≤ rat_abs q / pow2Rat (e - 112)
        rw [two_pow_eq_pow2Rat 112, show ((112 : Nat) : Int) = e - (e - 112) by omega, ← pow2Rat_div_eq]
        exact (rat_div_le_div_iff_mul_le hpow_g hpow_g).mpr (Rat.mul_le_mul_of_nonneg_right hb.1 (Rat.le_of_lt hpow_g))
      have hsc_hi : scaled < ((2 ^ 113 : Nat) : Rat) := by
        change rat_abs q / pow2Rat (e - 112) < ((2 ^ 113 : Nat) : Rat)
        rw [two_pow_eq_pow2Rat 113]
        have heq : pow2Rat ((113 : Nat) : Int) = pow2Rat (e + 1) / pow2Rat (e - 112) := by
          rw [pow2Rat_div_eq]; exact congrArg pow2Rat (by omega)
        rw [heq]
        exact (rat_div_lt_div_iff_mul_lt hpow_g hpow_g).mpr (Rat.mul_lt_mul_of_pos_right hb.2 hpow_g)
      have hmb := roundUnitRNE_bounds_prec (p := 113) hsc_lo hsc_hi
      have hval : (roundPosNormal128 (decide (q < 0)) (rat_abs q)).toRat =
          (if q < 0 then -1 else 1) * ((roundUnitRNE scaled : Nat) : Rat) * pow2Rat (e - 112) := by
        by_cases hm : roundUnitRNE scaled < 2 ^ 113
        · have he1 : 1 ≤ e + 16383 := by omega
          have he2 : e + 16383 ≤ 32766 := by omega
          have hdef : roundPosNormal128 (decide (q < 0)) (rat_abs q) =
              ⟨decide (q < 0), (e + 16383).toNat, roundUnitRNE scaled - 2 ^ 112, by omega, sub_two_pow_lt (p := 112) hm⟩ := by
            unfold roundPosNormal128; dsimp only
            rw [if_neg he_ov, if_neg hnot_uf, dif_pos hm, dif_pos he1, dif_pos he2]
          rw [hdef, toRat128_normal _ (by simp; omega) (by simp; omega)]
          dsimp only
          rw [Nat.add_sub_of_le hmb.1, show ((e + 16383).toNat : Int) - 16495 = e - 112 by omega]
          by_cases hqn : q < 0 <;> simp [hqn]
        · have hm_eq : roundUnitRNE scaled = 2 ^ 113 := Nat.le_antisymm hmb.2 (Nat.not_lt.mp hm)
          have he2 : e + 16384 ≤ 32766 := by
            unfold roundPosNormal128 at h_fin; dsimp only at h_fin
            rw [if_neg he_ov, if_neg hnot_uf, dif_neg hm] at h_fin
            by_cases hc : e + 16384 ≤ 32766
            · exact hc
            · exfalso; rw [dif_neg hc] at h_fin
              by_cases hqn : q < 0
              · simp only [hqn, decide_true, ↓reduceIte] at h_fin; exact not_isFiniteNormal_negInf128 h_fin
              · simp only [hqn, decide_false, Bool.false_eq_true, ↓reduceIte] at h_fin; exact not_isFiniteNormal_posInf128 h_fin
          have hdef : roundPosNormal128 (decide (q < 0)) (rat_abs q) =
              ⟨decide (q < 0), (e + 16384).toNat, 0, by omega, Nat.two_pow_pos 112⟩ := by
            unfold roundPosNormal128; dsimp only
            rw [if_neg he_ov, if_neg hnot_uf, dif_neg hm, dif_pos he2]
          rw [hdef, toRat128_normal _ (by simp; omega) (by simp; omega)]
          dsimp only
          rw [Nat.add_zero, show ((e + 16384).toNat : Int) - 16495 = e - 111 by omega,
              hm_eq, two_pow_eq_pow2Rat 112, two_pow_eq_pow2Rat 113]
          by_cases hqn : q < 0
          · simp only [hqn, decide_true, ↓reduceIte]
            rw [Rat.mul_assoc (-1 : Rat) (pow2Rat ((112 : Nat) : Int)) _,
                Rat.mul_assoc (-1 : Rat) (pow2Rat ((113 : Nat) : Int)) _,
                ← pow2Rat_add, ← pow2Rat_add,
                show ((112 : Nat) : Int) + (e - 111) = ((113 : Nat) : Int) + (e - 112) by omega]
          · simp only [hqn, decide_false, Bool.false_eq_true, ↓reduceIte]
            rw [Rat.mul_assoc (1 : Rat) (pow2Rat ((112 : Nat) : Int)) _,
                Rat.mul_assoc (1 : Rat) (pow2Rat ((113 : Nat) : Int)) _,
                ← pow2Rat_add, ← pow2Rat_add,
                show ((112 : Nat) : Int) + (e - 111) = ((113 : Nat) : Int) + (e - 112) by omega]
      rw [hval, unit_roundoff_128_eq_pow2]
      exact round_normal_rel_bound (p := 113) (by decide) hq0

-- ============================================================================
-- §3. IEEE-754 Binary256 (`BFloat256`, prec = 237, u = 2⁻²³⁷)
-- ============================================================================

def unit_roundoff_256 : Rat := 1 / (2 ^ (237 : Nat) : Rat)

private theorem unit_roundoff_256_eq_pow2 : unit_roundoff_256 = pow2Rat (-237) := by
  unfold unit_roundoff_256
  rw [two_pow_rat_eq_nat 237, ← pow2Rat_neg_eq_inv_nat 237]
  rfl

structure BFloat256 where
  sign   : Bool
  exp    : Nat
  frac   : Nat
  h_exp  : exp < 524288
  h_frac : frac < 2 ^ 236
  deriving DecidableEq, Repr

def zero256 (neg : Bool) : BFloat256 := ⟨neg, 0, 0, by decide, Nat.two_pow_pos 236⟩
def posInf256 : BFloat256 := ⟨false, 524287, 0, by decide, Nat.two_pow_pos 236⟩
def negInf256 : BFloat256 := ⟨true, 524287, 0, by decide, Nat.two_pow_pos 236⟩
def qNaN256 : BFloat256 :=
  ⟨false, 524287, 2 ^ 235, by decide, Nat.pow_lt_pow_right (by decide : 1 < 2) (by decide : 235 < 236)⟩

def BFloat256.IsFiniteNormal (x : BFloat256) : Prop :=
  (x.exp = 0 ∧ x.frac = 0) ∨ (1 ≤ x.exp ∧ x.exp ≤ 524286)

private theorem not_isFiniteNormal_posInf256 : ¬ posInf256.IsFiniteNormal := by
  rintro (⟨h, _⟩ | ⟨_, h⟩)
  · exact absurd h (by decide : (524287 : Nat) ≠ 0)
  · exact Nat.lt_irrefl 524286 (Nat.lt_of_lt_of_le (by decide : 524286 < 524287) h)

private theorem not_isFiniteNormal_negInf256 : ¬ negInf256.IsFiniteNormal := by
  rintro (⟨h, _⟩ | ⟨_, h⟩)
  · exact absurd h (by decide : (524287 : Nat) ≠ 0)
  · exact Nat.lt_irrefl 524286 (Nat.lt_of_lt_of_le (by decide : 524286 < 524287) h)

def BFloat256.toRat (x : BFloat256) : Rat :=
  if x.exp == 524287 then 0
  else if x.exp == 0 then
    if x.frac == 0 then 0
    else (if x.sign then -1 else 1) * (x.frac : Rat) * pow2Rat (-262378)
  else
    (if x.sign then -1 else 1) * ((2 ^ 236 + x.frac : Nat) : Rat) * pow2Rat ((x.exp : Int) - 262379)

private theorem toRat256_normal (x : BFloat256) (h1 : x.exp ≠ 524287) (h2 : x.exp ≠ 0) :
    x.toRat = (if x.sign then -1 else 1) * ((2 ^ 236 + x.frac : Nat) : Rat) * pow2Rat ((x.exp : Int) - 262379) := by
  unfold BFloat256.toRat
  rw [beq_false_of_ne h1, beq_false_of_ne h2]; rfl

def roundPosNormal256 (neg : Bool) (r : Rat) : BFloat256 :=
  let e := binadeExp r
  if e > 262143 then (if neg then negInf256 else posInf256)
  else if e < -262142 then
    let m := roundUnitRNE (r / pow2Rat (-262378))
    if h : m < 2 ^ 236 then ⟨neg, 0, m, by decide, h⟩
    else ⟨neg, 1, 0, by decide, Nat.two_pow_pos 236⟩
  else
    let m := roundUnitRNE (r / pow2Rat (e - 236))
    if hm : m < 2 ^ 237 then
      if he1 : 1 ≤ e + 262143 then
        if he2 : e + 262143 ≤ 524286 then
          ⟨neg, (e + 262143).toNat, m - 2 ^ 236, by omega, sub_two_pow_lt (p := 236) hm⟩
        else (if neg then negInf256 else posInf256)
      else (if neg then negInf256 else posInf256)
    else
      if he2 : e + 262144 ≤ 524286 then
        ⟨neg, (e + 262144).toNat, 0, by omega, Nat.two_pow_pos 236⟩
      else (if neg then negInf256 else posInf256)

def roundRatRNE256 (q : Rat) : BFloat256 :=
  if q == 0 then zero256 false
  else roundPosNormal256 (q < 0) (rat_abs q)

def NormalRange256 (q : Rat) : Prop :=
  q = 0 ∨ pow2Rat (-262142) ≤ rat_abs q

theorem roundRatRNE256_rel_bound (q : Rat)
    (h_nu : NormalRange256 q)
    (h_fin : (roundRatRNE256 q).IsFiniteNormal) :
    rat_abs ((roundRatRNE256 q).toRat - q) ≤ unit_roundoff_256 * rat_abs q := by
  by_cases hq0 : q = 0
  · subst hq0
    simp [roundRatRNE256, zero256, BFloat256.toRat, rat_abs, Rat.sub_eq_add_neg, Rat.zero_add, Rat.neg_zero]
  · have hq0b : (q == 0) = false := beq_false_of_ne hq0
    have hrpos : 0 < rat_abs q := by
      unfold rat_abs
      split <;> rename_i hle
      · exact Rat.lt_of_le_of_ne hle (Ne.symm hq0)
      · rw [rat_zero_sub]; exact rat_neg_pos.mpr (Rat.not_le.mp hle)
    have hb := binadeExp_bounds hrpos
    let e := binadeExp (rat_abs q)
    have he_nu : -262142 ≤ e := by
      rcases h_nu with hz | hlo
      · exact absurd hz hq0
      · have hlt := rat_lt_of_le_of_lt hlo hb.2
        by_cases hn : -262142 ≤ e
        · exact hn
        · exfalso; exact Rat.not_le.mpr hlt (pow2Rat_le_of_le (by omega))
    have hnot_uf : ¬ (e < -262142) := by omega
    have hrr : roundRatRNE256 q = roundPosNormal256 (q < 0) (rat_abs q) := by
      unfold roundRatRNE256; rw [hq0b]; exact if_neg Bool.noConfusion
    rw [hrr] at h_fin ⊢
    by_cases he_ov : e > 262143
    · exfalso; unfold roundPosNormal256 at h_fin; dsimp only at h_fin; rw [if_pos he_ov] at h_fin
      by_cases hqn : q < 0
      · simp only [hqn, decide_true, ↓reduceIte] at h_fin; exact not_isFiniteNormal_negInf256 h_fin
      · simp only [hqn, decide_false, Bool.false_eq_true, ↓reduceIte] at h_fin; exact not_isFiniteNormal_posInf256 h_fin
    · let scaled := rat_abs q / pow2Rat (e - 236)
      have hpow_g : (0 : Rat) < pow2Rat (e - 236) := pow2Rat_pos _
      have hsc_lo : ((2 ^ 236 : Nat) : Rat) ≤ scaled := by
        change ((2 ^ 236 : Nat) : Rat) ≤ rat_abs q / pow2Rat (e - 236)
        rw [two_pow_eq_pow2Rat 236, show ((236 : Nat) : Int) = e - (e - 236) by omega, ← pow2Rat_div_eq]
        exact (rat_div_le_div_iff_mul_le hpow_g hpow_g).mpr (Rat.mul_le_mul_of_nonneg_right hb.1 (Rat.le_of_lt hpow_g))
      have hsc_hi : scaled < ((2 ^ 237 : Nat) : Rat) := by
        change rat_abs q / pow2Rat (e - 236) < ((2 ^ 237 : Nat) : Rat)
        rw [two_pow_eq_pow2Rat 237]
        have heq : pow2Rat ((237 : Nat) : Int) = pow2Rat (e + 1) / pow2Rat (e - 236) := by
          rw [pow2Rat_div_eq]; exact congrArg pow2Rat (by omega)
        rw [heq]
        exact (rat_div_lt_div_iff_mul_lt hpow_g hpow_g).mpr (Rat.mul_lt_mul_of_pos_right hb.2 hpow_g)
      have hmb := roundUnitRNE_bounds_prec (p := 237) hsc_lo hsc_hi
      have hval : (roundPosNormal256 (decide (q < 0)) (rat_abs q)).toRat =
          (if q < 0 then -1 else 1) * ((roundUnitRNE scaled : Nat) : Rat) * pow2Rat (e - 236) := by
        by_cases hm : roundUnitRNE scaled < 2 ^ 237
        · have he1 : 1 ≤ e + 262143 := by omega
          have he2 : e + 262143 ≤ 524286 := by omega
          have hdef : roundPosNormal256 (decide (q < 0)) (rat_abs q) =
              ⟨decide (q < 0), (e + 262143).toNat, roundUnitRNE scaled - 2 ^ 236, by omega, sub_two_pow_lt (p := 236) hm⟩ := by
            unfold roundPosNormal256; dsimp only
            rw [if_neg he_ov, if_neg hnot_uf, dif_pos hm, dif_pos he1, dif_pos he2]
          rw [hdef, toRat256_normal _ (by simp; omega) (by simp; omega)]
          dsimp only
          rw [Nat.add_sub_of_le hmb.1, show ((e + 262143).toNat : Int) - 262379 = e - 236 by omega]
          by_cases hqn : q < 0 <;> simp [hqn]
        · have hm_eq : roundUnitRNE scaled = 2 ^ 237 := Nat.le_antisymm hmb.2 (Nat.not_lt.mp hm)
          have he2 : e + 262144 ≤ 524286 := by
            unfold roundPosNormal256 at h_fin; dsimp only at h_fin
            rw [if_neg he_ov, if_neg hnot_uf, dif_neg hm] at h_fin
            by_cases hc : e + 262144 ≤ 524286
            · exact hc
            · exfalso; rw [dif_neg hc] at h_fin
              by_cases hqn : q < 0
              · simp only [hqn, decide_true, ↓reduceIte] at h_fin; exact not_isFiniteNormal_negInf256 h_fin
              · simp only [hqn, decide_false, Bool.false_eq_true, ↓reduceIte] at h_fin; exact not_isFiniteNormal_posInf256 h_fin
          have hdef : roundPosNormal256 (decide (q < 0)) (rat_abs q) =
              ⟨decide (q < 0), (e + 262144).toNat, 0, by omega, Nat.two_pow_pos 236⟩ := by
            unfold roundPosNormal256; dsimp only
            rw [if_neg he_ov, if_neg hnot_uf, dif_neg hm, dif_pos he2]
          rw [hdef, toRat256_normal _ (by simp; omega) (by simp; omega)]
          dsimp only
          rw [Nat.add_zero, show ((e + 262144).toNat : Int) - 262379 = e - 235 by omega,
              hm_eq, two_pow_eq_pow2Rat 236, two_pow_eq_pow2Rat 237]
          by_cases hqn : q < 0
          · simp only [hqn, decide_true, ↓reduceIte]
            rw [Rat.mul_assoc (-1 : Rat) (pow2Rat ((236 : Nat) : Int)) _,
                Rat.mul_assoc (-1 : Rat) (pow2Rat ((237 : Nat) : Int)) _,
                ← pow2Rat_add, ← pow2Rat_add,
                show ((236 : Nat) : Int) + (e - 235) = ((237 : Nat) : Int) + (e - 236) by omega]
          · simp only [hqn, decide_false, Bool.false_eq_true, ↓reduceIte]
            rw [Rat.mul_assoc (1 : Rat) (pow2Rat ((236 : Nat) : Int)) _,
                Rat.mul_assoc (1 : Rat) (pow2Rat ((237 : Nat) : Int)) _,
                ← pow2Rat_add, ← pow2Rat_add,
                show ((236 : Nat) : Int) + (e - 235) = ((237 : Nat) : Int) + (e - 236) by omega]
      rw [hval, unit_roundoff_256_eq_pow2]
      exact round_normal_rel_bound (p := 237) (by decide) hq0

-- ============================================================================
-- §4. Exact Preservation of BFloat64 Tacrolimus DDI Counterexamples
-- ============================================================================

private theorem binadeExp_eq_of_bounds {r : Rat} {e : Int}
    (hr : 0 < r) (hlo : pow2Rat e ≤ r) (hhi : r < pow2Rat (e + 1)) :
    binadeExp r = e := by
  have hb := binadeExp_bounds hr
  have h1 : binadeExp r < e + 1 := by
    by_cases h : binadeExp r < e + 1
    · exact h
    · exfalso
      exact Rat.not_le.mpr (rat_lt_of_lt_of_le hhi (pow2Rat_le_of_le (by omega))) hb.1
  have h2 : e < binadeExp r + 1 := by
    by_cases h : e < binadeExp r + 1
    · exact h
    · exfalso
      exact Rat.not_le.mpr (rat_lt_of_lt_of_le hb.2 (pow2Rat_le_of_le (by omega))) hlo
  omega

private theorem roundRatRNE128_exact_dyadic {m : Nat} {e : Int}
    (hm_lo : 2 ^ 112 ≤ m) (hm_hi : m < 2 ^ 113)
    (he1 : 1 ≤ e + 16383) (he2 : e + 16383 ≤ 32766) :
    (roundRatRNE128 ((m : Rat) * pow2Rat (e - 112))).toRat = (m : Rat) * pow2Rat (e - 112) := by
  let q := (m : Rat) * pow2Rat (e - 112)
  have hm_pos : (0 : Rat) < (m : Rat) := Rat.natCast_pos.mpr (by omega)
  have hq_pos : 0 < q := Rat.mul_pos hm_pos (pow2Rat_pos _)
  have hlo : pow2Rat e ≤ q := by
    change pow2Rat e ≤ (m : Rat) * pow2Rat (e - 112)
    have heq : pow2Rat e = ((2 ^ 112 : Nat) : Rat) * pow2Rat (e - 112) := by
      rw [two_pow_eq_pow2Rat 112, ← pow2Rat_add]; exact congrArg pow2Rat (by omega)
    rw [heq]
    exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr hm_lo) (pow2Rat_nonneg _)
  have hhi : q < pow2Rat (e + 1) := by
    change (m : Rat) * pow2Rat (e - 112) < pow2Rat (e + 1)
    have heq : pow2Rat (e + 1) = ((2 ^ 113 : Nat) : Rat) * pow2Rat (e - 112) := by
      rw [two_pow_eq_pow2Rat 113, ← pow2Rat_add]; exact congrArg pow2Rat (by omega)
    rw [heq]
    exact Rat.mul_lt_mul_of_pos_right (Rat.natCast_lt_natCast.mpr hm_hi) (pow2Rat_pos _)
  have hbe : binadeExp q = e := binadeExp_eq_of_bounds hq_pos hlo hhi
  have hsc : q / pow2Rat (e - 112) = (m : Rat) := Rat.mul_div_cancel (pow2Rat_ne_zero _)
  have hru : roundUnitRNE (q / pow2Rat (e - 112)) = m := by
    rw [hsc]; exact roundUnitRNE_exact_nat m
  have hq0 : (q == 0) = false := beq_false_of_ne (Rat.ne_of_gt hq_pos)
  have hqn : decide (q < 0) = false := by
    simp [Rat.not_lt.mpr (Rat.le_of_lt hq_pos)]
  have hru' : roundUnitRNE (q / pow2Rat (binadeExp q - 112)) = m := by rwa [hbe]
  have hdef : roundRatRNE128 q = ⟨false, (e + 16383).toNat, m - 2 ^ 112, by omega, sub_two_pow_lt (p := 112) hm_hi⟩ := by
    unfold roundRatRNE128
    simp only [hq0, Bool.false_eq_true, ↓reduceIte, hqn, rat_abs_of_nonneg (Rat.le_of_lt hq_pos)]
    unfold roundPosNormal128; dsimp only
    rw [if_neg (by omega), if_neg (by omega), dif_pos (by omega), dif_pos (by omega), dif_pos (by omega)]
    simp only [BFloat128.mk.injEq]
    exact ⟨trivial, by rw [hbe], by rw [hru']⟩
  change (roundRatRNE128 q).toRat = q
  rw [hdef, toRat128_normal _ (by simp; omega) (by simp; omega)]
  dsimp only
  rw [Nat.add_sub_of_le hm_lo, show ((e + 16383).toNat : Int) - 16495 = e - 112 by omega]
  simp [q]

private theorem roundRatRNE256_exact_dyadic {m : Nat} {e : Int}
    (hm_lo : 2 ^ 236 ≤ m) (hm_hi : m < 2 ^ 237)
    (he1 : 1 ≤ e + 262143) (he2 : e + 262143 ≤ 524286) :
    (roundRatRNE256 ((m : Rat) * pow2Rat (e - 236))).toRat = (m : Rat) * pow2Rat (e - 236) := by
  let q := (m : Rat) * pow2Rat (e - 236)
  have hm_pos : (0 : Rat) < (m : Rat) := Rat.natCast_pos.mpr (by omega)
  have hq_pos : 0 < q := Rat.mul_pos hm_pos (pow2Rat_pos _)
  have hlo : pow2Rat e ≤ q := by
    change pow2Rat e ≤ (m : Rat) * pow2Rat (e - 236)
    have heq : pow2Rat e = ((2 ^ 236 : Nat) : Rat) * pow2Rat (e - 236) := by
      rw [two_pow_eq_pow2Rat 236, ← pow2Rat_add]; exact congrArg pow2Rat (by omega)
    rw [heq]
    exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr hm_lo) (pow2Rat_nonneg _)
  have hhi : q < pow2Rat (e + 1) := by
    change (m : Rat) * pow2Rat (e - 236) < pow2Rat (e + 1)
    have heq : pow2Rat (e + 1) = ((2 ^ 237 : Nat) : Rat) * pow2Rat (e - 236) := by
      rw [two_pow_eq_pow2Rat 237, ← pow2Rat_add]; exact congrArg pow2Rat (by omega)
    rw [heq]
    exact Rat.mul_lt_mul_of_pos_right (Rat.natCast_lt_natCast.mpr hm_hi) (pow2Rat_pos _)
  have hbe : binadeExp q = e := binadeExp_eq_of_bounds hq_pos hlo hhi
  have hsc : q / pow2Rat (e - 236) = (m : Rat) := Rat.mul_div_cancel (pow2Rat_ne_zero _)
  have hru : roundUnitRNE (q / pow2Rat (e - 236)) = m := by
    rw [hsc]; exact roundUnitRNE_exact_nat m
  have hq0 : (q == 0) = false := beq_false_of_ne (Rat.ne_of_gt hq_pos)
  have hqn : decide (q < 0) = false := by
    simp [Rat.not_lt.mpr (Rat.le_of_lt hq_pos)]
  have hru' : roundUnitRNE (q / pow2Rat (binadeExp q - 236)) = m := by rwa [hbe]
  have hdef : roundRatRNE256 q = ⟨false, (e + 262143).toNat, m - 2 ^ 236, by omega, sub_two_pow_lt (p := 236) hm_hi⟩ := by
    unfold roundRatRNE256
    simp only [hq0, Bool.false_eq_true, ↓reduceIte, hqn, rat_abs_of_nonneg (Rat.le_of_lt hq_pos)]
    unfold roundPosNormal256; dsimp only
    rw [if_neg (by omega), if_neg (by omega), dif_pos (by omega), dif_pos (by omega), dif_pos (by omega)]
    simp only [BFloat256.mk.injEq]
    exact ⟨trivial, by rw [hbe], by rw [hru']⟩
  change (roundRatRNE256 q).toRat = q
  rw [hdef, toRat256_normal _ (by simp; omega) (by simp; omega)]
  dsimp only
  rw [Nat.add_sub_of_le hm_lo, show ((e + 262143).toNat : Int) - 262379 = e - 236 by omega]
  simp [q]

private theorem width_pair_helpers :
    let eps := pow2Rat (-52)
    ((1 : Rat) + (1 + 3 * eps)) = 2 + 3 * eps ∧
    ((1 + eps) + (1 + 3 * eps)) = 2 + 4 * eps ∧
    ((1 + eps) + (1 + 3 * eps)) - ((1 : Rat) + (1 + 3 * eps)) = eps ∧
    ((1 : Rat) + (1 + 3 * eps)) < ((1 + eps) + (1 + 3 * eps)) := by
  dsimp only
  have hs1 : (1 : Rat) + (1 + 3 * pow2Rat (-52)) = 2 + 3 * pow2Rat (-52) := by
    rw [← Rat.add_assoc, rat_one_add_one]
  have hs2 : (1 + pow2Rat (-52)) + (1 + 3 * pow2Rat (-52)) = 2 + 4 * pow2Rat (-52) := by
    rw [Rat.add_assoc 1 (pow2Rat (-52)) _, ← Rat.add_assoc (pow2Rat (-52)) 1 _,
        Rat.add_comm (pow2Rat (-52)) 1, Rat.add_assoc 1 (pow2Rat (-52)) _,
        ← Rat.add_assoc 1 1 _, rat_one_add_one]
    congr 1
    calc pow2Rat (-52) + 3 * pow2Rat (-52)
        = 1 * pow2Rat (-52) + 3 * pow2Rat (-52) := by rw [Rat.one_mul]
      _ = (1 + 3) * pow2Rat (-52) := (Rat.add_mul 1 3 (pow2Rat (-52))).symm
      _ = 4 * pow2Rat (-52) := by rw [rat_one_add_three]
  have hd : ((1 + pow2Rat (-52)) + (1 + 3 * pow2Rat (-52))) - ((1 : Rat) + (1 + 3 * pow2Rat (-52))) = pow2Rat (-52) := by
    rw [Rat.add_comm 1 (pow2Rat (-52)), Rat.add_assoc (pow2Rat (-52)) 1 _,
        Rat.sub_eq_add_neg, Rat.add_assoc, Rat.add_neg_cancel, Rat.add_zero]
  have hlt : (1 : Rat) + (1 + 3 * pow2Rat (-52)) < (1 + pow2Rat (-52)) + (1 + 3 * pow2Rat (-52)) := by
    have s := (Rat.add_lt_add_right (c := (1 : Rat) + 3 * pow2Rat (-52))).mpr
      (show (1 : Rat) < 1 + pow2Rat (-52) from by
        have hp := (Rat.add_lt_add_left (c := (1 : Rat))).mpr (pow2Rat_pos (-52))
        rwa [Rat.add_zero] at hp)
    exact s
  exact ⟨hs1, hs2, hd, hlt⟩

/-- Exact resolution of `addB64_rne_collapses_width_counterexample` in `BFloat128`:
    on `(a_lo = 1, a_hi = 1 + 2⁻⁵², b = 1 + 3·2⁻⁵²)`, binary128 RNE preserves
    the exact interval width `2⁻⁵² > 0`. -/
theorem addB128_preserves_b64_collapsed_width :
    let a_lo : Rat := 1
    let a_hi : Rat := 1 + pow2Rat (-52)
    let b    : Rat := 1 + 3 * pow2Rat (-52)
    (roundRatRNE128 (a_hi + b)).toRat - (roundRatRNE128 (a_lo + b)).toRat = pow2Rat (-52) ∧
    (roundRatRNE128 (a_lo + b)).toRat < (roundRatRNE128 (a_hi + b)).toRat := by
  dsimp only
  obtain ⟨hs1, hs2, hd, hlt⟩ := width_pair_helpers
  have h1 : (1 : Rat) + (1 + 3 * pow2Rat (-52)) =
      ((2 ^ 112 + 3 * 2 ^ 59 : Nat) : Rat) * pow2Rat (1 - 112) := by
    rw [hs1, Rat.natCast_add, Rat.natCast_mul, Rat.add_mul,
        two_pow_eq_pow2Rat 112, two_pow_eq_pow2Rat 59,
        ← pow2Rat_add, Rat.mul_assoc, ← pow2Rat_add,
        show ((112 : Nat) : Int) + (1 - 112) = 1 by omega,
        show ((59 : Nat) : Int) + (1 - 112) = -52 by omega, pow2Rat_1_eq]
    rfl
  have h2 : (1 + pow2Rat (-52)) + (1 + 3 * pow2Rat (-52)) =
      ((2 ^ 112 + 4 * 2 ^ 59 : Nat) : Rat) * pow2Rat (1 - 112) := by
    rw [hs2, Rat.natCast_add, Rat.natCast_mul, Rat.add_mul,
        two_pow_eq_pow2Rat 112, two_pow_eq_pow2Rat 59,
        ← pow2Rat_add, Rat.mul_assoc, ← pow2Rat_add,
        show ((112 : Nat) : Int) + (1 - 112) = 1 by omega,
        show ((59 : Nat) : Int) + (1 - 112) = -52 by omega, pow2Rat_1_eq]
    rfl
  have hr1 : (roundRatRNE128 ((1 : Rat) + (1 + 3 * pow2Rat (-52)))).toRat =
      (1 : Rat) + (1 + 3 * pow2Rat (-52)) := by
    rw [h1]; exact roundRatRNE128_exact_dyadic (e := 1) (by omega) (by omega) (by omega) (by omega)
  have hr2 : (roundRatRNE128 ((1 + pow2Rat (-52)) + (1 + 3 * pow2Rat (-52)))).toRat =
      (1 + pow2Rat (-52)) + (1 + 3 * pow2Rat (-52)) := by
    rw [h2]; exact roundRatRNE128_exact_dyadic (e := 1) (by omega) (by omega) (by omega) (by omega)
  rw [hr1, hr2]
  exact ⟨hd, hlt⟩

/-- Exact resolution of `addB64_rne_collapses_width_counterexample` in `BFloat256`:
    on `(a_lo = 1, a_hi = 1 + 2⁻⁵², b = 1 + 3·2⁻⁵²)`, binary256 RNE preserves
    the exact interval width `2⁻⁵² > 0`. -/
theorem addB256_preserves_b64_collapsed_width :
    let a_lo : Rat := 1
    let a_hi : Rat := 1 + pow2Rat (-52)
    let b    : Rat := 1 + 3 * pow2Rat (-52)
    (roundRatRNE256 (a_hi + b)).toRat - (roundRatRNE256 (a_lo + b)).toRat = pow2Rat (-52) ∧
    (roundRatRNE256 (a_lo + b)).toRat < (roundRatRNE256 (a_hi + b)).toRat := by
  dsimp only
  obtain ⟨hs1, hs2, hd, hlt⟩ := width_pair_helpers
  have h1 : (1 : Rat) + (1 + 3 * pow2Rat (-52)) =
      ((2 ^ 236 + 3 * 2 ^ 183 : Nat) : Rat) * pow2Rat (1 - 236) := by
    rw [hs1, Rat.natCast_add, Rat.natCast_mul, Rat.add_mul,
        two_pow_eq_pow2Rat 236, two_pow_eq_pow2Rat 183,
        ← pow2Rat_add, Rat.mul_assoc, ← pow2Rat_add,
        show ((236 : Nat) : Int) + (1 - 236) = 1 by omega,
        show ((183 : Nat) : Int) + (1 - 236) = -52 by omega, pow2Rat_1_eq]
    rfl
  have h2 : (1 + pow2Rat (-52)) + (1 + 3 * pow2Rat (-52)) =
      ((2 ^ 236 + 4 * 2 ^ 183 : Nat) : Rat) * pow2Rat (1 - 236) := by
    rw [hs2, Rat.natCast_add, Rat.natCast_mul, Rat.add_mul,
        two_pow_eq_pow2Rat 236, two_pow_eq_pow2Rat 183,
        ← pow2Rat_add, Rat.mul_assoc, ← pow2Rat_add,
        show ((236 : Nat) : Int) + (1 - 236) = 1 by omega,
        show ((183 : Nat) : Int) + (1 - 236) = -52 by omega, pow2Rat_1_eq]
    rfl
  have hr1 : (roundRatRNE256 ((1 : Rat) + (1 + 3 * pow2Rat (-52)))).toRat =
      (1 : Rat) + (1 + 3 * pow2Rat (-52)) := by
    rw [h1]; exact roundRatRNE256_exact_dyadic (e := 1) (by omega) (by omega) (by omega) (by omega)
  have hr2 : (roundRatRNE256 ((1 + pow2Rat (-52)) + (1 + 3 * pow2Rat (-52)))).toRat =
      (1 + pow2Rat (-52)) + (1 + 3 * pow2Rat (-52)) := by
    rw [h2]; exact roundRatRNE256_exact_dyadic (e := 1) (by omega) (by omega) (by omega) (by omega)
  rw [hr1, hr2]
  exact ⟨hd, hlt⟩

/-- Any rounding operator with relative error `u ≤ 2⁻⁶⁰` (which covers both
    `BFloat128` at `u = 2⁻¹¹³` and `BFloat256` at `u = 2⁻²³⁷`) preserves strict
    order `fl(fBoost(c1)) < fl(fBoost(c2))` on the exact `BFloat64` counterexample. -/
theorem fBoost_strict_monotone_of_unit_roundoff_le
    {u y1 y2 : Rat}
    (hu_le : u ≤ pow2Rat (-60))
    (hy1 : rat_abs (y1 - (7 : Rat) / (8 + pow2Rat (-50))) ≤ u * ((7 : Rat) / (8 + pow2Rat (-50))))
    (hy2 : rat_abs (y2 - (7 + pow2Rat (-50)) / (8 + 2 * pow2Rat (-50))) ≤ u * ((7 + pow2Rat (-50)) / (8 + 2 * pow2Rat (-50)))) :
    y1 < y2 := by
  let eps := pow2Rat (-50)
  have heps_pos : 0 < eps := pow2Rat_pos (-50)
  have hd1_pos : (0 : Rat) < 8 + eps :=
    rat_lt_trans (rat_zero_lt_nat (n := 8) (by decide))
      (by have hs := (Rat.add_lt_add_left (c := (8 : Rat))).mpr heps_pos; rwa [Rat.add_zero] at hs)
  have hd2_pos : (0 : Rat) < 8 + 2 * eps :=
    rat_lt_trans (rat_zero_lt_nat (n := 8) (by decide))
      (by have hs := (Rat.add_lt_add_left (c := (8 : Rat))).mpr (Rat.mul_pos (rat_zero_lt_nat (n := 2) (by decide)) heps_pos); rwa [Rat.add_zero] at hs)
  let q1 : Rat := 7 / (8 + eps)
  let q2 : Rat := (7 + eps) / (8 + 2 * eps)
  have hq1_le_1 : q1 ≤ 1 := by
    have hres : (7 : Rat) / (8 + eps) ≤ (1 : Rat) / (1 : Rat) :=
      (rat_div_le_div_iff_mul_le hd1_pos (rat_zero_lt_nat (n := 1) (by decide))).mpr (by
        rw [show ((1 : Nat) : Rat) = 1 from rfl, Rat.mul_one, Rat.one_mul]
        exact Rat.le_of_lt (rat_lt_trans (Rat.natCast_lt_natCast.mpr (by decide : 7 < 8))
          (by have hs := (Rat.add_lt_add_left (c := (8 : Rat))).mpr heps_pos; rwa [Rat.add_zero] at hs)))
    rwa [show (1 : Rat) / (1 : Rat) = 1 by rw [Rat.div_def, show ((1 : Rat)⁻¹) = 1 from by rw [← Rat.one_mul (1⁻¹), Rat.mul_inv_cancel 1 (by decide)], Rat.mul_one]] at hres
  have hq2_le_1 : q2 ≤ 1 := by
    have hres : (7 + eps) / (8 + 2 * eps) ≤ (1 : Rat) / (1 : Rat) :=
      (rat_div_le_div_iff_mul_le hd2_pos (rat_zero_lt_nat (n := 1) (by decide))).mpr (by
        rw [show ((1 : Nat) : Rat) = 1 from rfl, Rat.mul_one, Rat.one_mul]
        have hle : 7 + eps ≤ 8 + eps := (Rat.add_le_add_right).mpr (Rat.natCast_le_natCast.mpr (by decide : 7 ≤ 8))
        have hlt : 8 + eps ≤ 8 + 2 * eps := by
          apply (Rat.add_le_add_left).mpr
          have hs := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr (by decide : 1 ≤ 2)) (Rat.le_of_lt heps_pos)
          rw [show ((1 : Nat) : Rat) = 1 from rfl, Rat.one_mul, show ((2 : Nat) : Rat) = 2 from rfl] at hs
          exact hs
        exact Rat.le_trans hle hlt)
    rwa [show (1 : Rat) / (1 : Rat) = 1 by rw [Rat.div_def, show ((1 : Rat)⁻¹) = 1 from by rw [← Rat.one_mul (1⁻¹), Rat.mul_inv_cancel 1 (by decide)], Rat.mul_one]] at hres
  have hq1_nn : 0 ≤ q1 := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr hd1_pos))
  have hq2_nn : 0 ≤ q2 := Rat.mul_nonneg
    (Rat.add_nonneg Rat.natCast_nonneg (Rat.le_of_lt heps_pos)) (Rat.le_of_lt (Rat.inv_pos.mpr hd2_pos))
  have hu1 : u * q1 ≤ pow2Rat (-60) := Rat.le_trans
    (Rat.mul_le_mul_of_nonneg_right hu_le hq1_nn)
    (by have := Rat.mul_le_mul_of_nonneg_left hq1_le_1 (pow2Rat_nonneg (-60)); rwa [Rat.mul_one] at this)
  have hu2 : u * q2 ≤ pow2Rat (-60) := Rat.le_trans
    (Rat.mul_le_mul_of_nonneg_right hu_le hq2_nn)
    (by have := Rat.mul_le_mul_of_nonneg_left hq2_le_1 (pow2Rat_nonneg (-60)); rwa [Rat.mul_one] at this)
  have hy1_hi : y1 ≤ q1 + pow2Rat (-60) := (rat_abs_sub_le_iff.mp (Rat.le_trans hy1 hu1)).2
  have hy2_lo : q2 - pow2Rat (-60) ≤ y2 := (rat_abs_sub_le_iff.mp (Rat.le_trans hy2 hu2)).1
  have hden_pos : (0 : Rat) < (8 + 2 * eps) * (8 + eps) := Rat.mul_pos hd2_pos hd1_pos
  have hgap : pow2Rat (-57) < q2 - q1 := by
    have hnum : q2 - q1 = (eps + eps * eps) / ((8 + 2 * eps) * (8 + eps)) := by
      have hne1 : 8 + eps ≠ 0 := Rat.ne_of_gt hd1_pos
      have hne2 : 8 + 2 * eps ≠ 0 := Rat.ne_of_gt hd2_pos
      have hden_ne : (8 + 2 * eps) * (8 + eps) ≠ 0 := Rat.ne_of_gt hden_pos
      have hl : (q2 - q1) * ((8 + 2 * eps) * (8 + eps)) = eps + eps * eps := by
        rw [rat_sub_mul]
        have s1 : q2 * ((8 + 2 * eps) * (8 + eps)) = (7 + eps) * (8 + eps) := by
          dsimp [q2]; rw [← Rat.mul_assoc, Rat.div_mul_cancel hne2]
        have s2 : q1 * ((8 + 2 * eps) * (8 + eps)) = 7 * (8 + 2 * eps) := by
          dsimp [q1]; rw [Rat.mul_comm (8 + 2 * eps), ← Rat.mul_assoc, Rat.div_mul_cancel hne1]
        rw [s1, s2, Rat.add_mul 7 eps (8 + eps), Rat.mul_add 7 8 eps, Rat.mul_add eps 8 eps,
            Rat.mul_add 7 8 (2 * eps),
            show 7 * (2 * eps) = 14 * eps by rw [← Rat.mul_assoc, rat_seven_mul_two],
            show eps * 8 = 8 * eps by rw [Rat.mul_comm],
            show 7 * 8 + 7 * eps + (8 * eps + eps * eps) = (7 * 8 + 14 * eps) + (eps + eps * eps) by
              rw [Rat.add_assoc (7 * 8), ← Rat.add_assoc (7 * eps),
                  show 7 * eps + 8 * eps = 15 * eps by rw [← Rat.add_mul, rat_seven_add_eight],
                  show 15 * eps = 14 * eps + eps by
                    calc 15 * eps = (14 + 1) * eps := by rw [rat_fourteen_add_one]
                      _ = 14 * eps + 1 * eps := Rat.add_mul 14 1 eps
                      _ = 14 * eps + eps := by rw [Rat.one_mul],
                  Rat.add_assoc (14 * eps), ← Rat.add_assoc (7 * 8)]]
        rw [Rat.add_comm (7 * 8 + 14 * eps), Rat.sub_eq_add_neg, Rat.add_assoc,
            Rat.add_neg_cancel, Rat.add_zero]
      calc q2 - q1 = ((q2 - q1) * ((8 + 2 * eps) * (8 + eps))) / ((8 + 2 * eps) * (8 + eps)) := by
              rw [Rat.mul_div_cancel hden_ne]
        _ = (eps + eps * eps) / ((8 + 2 * eps) * (8 + eps)) := by rw [hl]
    rw [hnum, show pow2Rat (-57) = eps / 128 by dsimp [eps]; rw [← pow2Rat_7_eq, pow2Rat_div_eq]; congr 1]
    change eps / ((128 : Nat) : Rat) < (eps + eps * eps) / ((8 + 2 * eps) * (8 + eps))
    rw [rat_div_lt_div_iff_mul_lt (rat_zero_lt_nat (n := 128) (by decide)) hden_pos]
    have hden_lt_128 : (8 + 2 * eps) * (8 + eps) < 128 := by
      have h1 : 8 + eps < 9 := by
        have hs := pow2Rat_lt_of_lt (by omega : (-50 : Int) < 0)
        rw [pow2Rat_0_eq] at hs
        have ha := (Rat.add_lt_add_left (c := (8 : Rat))).mpr hs
        rwa [rat_eight_add_one] at ha
      have h2 : 8 + 2 * eps < 9 := by
        have hs : 2 * eps < 1 := by
          have : pow2Rat 1 * pow2Rat (-50) = pow2Rat (-49) := by rw [← pow2Rat_add]; congr 1
          have hlt := pow2Rat_lt_of_lt (by omega : (-49 : Int) < 0)
          rw [pow2Rat_0_eq, ← this, pow2Rat_1_eq] at hlt
          exact hlt
        have ha := (Rat.add_lt_add_left (c := (8 : Rat))).mpr hs
        rwa [rat_eight_add_one] at ha
      have h81 := rat_lt_trans
        (Rat.mul_lt_mul_of_pos_right h2 hd1_pos)
        (Rat.mul_lt_mul_of_pos_left h1 (rat_zero_lt_nat (n := 9) (by decide)))
      exact rat_lt_trans h81 (show (9 : Rat) * (9 : Rat) < 128 from by
        change ((9 : Int) : Rat) * ((9 : Int) : Rat) < ((128 : Int) : Rat)
        rw [← Rat.intCast_mul]; exact Rat.intCast_lt_intCast.mpr (by decide))
    have hleft : eps * ((8 + 2 * eps) * (8 + eps)) < eps * 128 :=
      Rat.mul_lt_mul_of_pos_left hden_lt_128 heps_pos
    have hright : eps * 128 ≤ (eps + eps * eps) * 128 :=
      Rat.mul_le_mul_of_nonneg_right
        (by have := (Rat.add_le_add_left (c := eps)).mpr (Rat.mul_nonneg (Rat.le_of_lt heps_pos) (Rat.le_of_lt heps_pos))
            rwa [Rat.add_zero] at this)
        Rat.natCast_nonneg
    exact rat_lt_of_lt_of_le hleft hright
  have h2u_lt : 2 * pow2Rat (-60) < pow2Rat (-57) := by
    rw [show (2 : Rat) * pow2Rat (-60) = pow2Rat (-59) by
      rw [← pow2Rat_1_eq, ← pow2Rat_add]; congr 1]
    exact pow2Rat_lt_of_lt (by omega)
  have hsum : q1 + pow2Rat (-60) < q2 - pow2Rat (-60) := by
    have hstep := rat_lt_trans h2u_lt hgap
    have s := (Rat.add_lt_add_left (c := q1 - pow2Rat (-60))).mpr hstep
    have hl : q1 - pow2Rat (-60) + 2 * pow2Rat (-60) = q1 + pow2Rat (-60) := by
      have h2x : (2 : Rat) * pow2Rat (-60) = pow2Rat (-60) + pow2Rat (-60) := by
        calc (2 : Rat) * pow2Rat (-60) = (1 + 1) * pow2Rat (-60) := by rw [rat_one_add_one]
          _ = 1 * pow2Rat (-60) + 1 * pow2Rat (-60) := Rat.add_mul 1 1 _
          _ = pow2Rat (-60) + pow2Rat (-60) := by rw [Rat.one_mul]
      rw [Rat.sub_eq_add_neg, h2x, Rat.add_assoc q1, ← Rat.add_assoc (-pow2Rat (-60)),
          Rat.neg_add_cancel, Rat.zero_add]
    have hr : q1 - pow2Rat (-60) + (q2 - q1) = q2 - pow2Rat (-60) := by
      rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.add_assoc q1,
          Rat.add_comm (-pow2Rat (-60)) (q2 + -q1), ← Rat.add_assoc q1,
          Rat.add_comm q2 (-q1), ← Rat.add_assoc q1 (-q1) q2, Rat.add_neg_cancel, Rat.zero_add]
      exact (Rat.sub_eq_add_neg q2 (pow2Rat (-60))).symm
    rwa [hl, hr] at s
  exact rat_lt_of_le_of_lt hy1_hi (rat_lt_of_lt_of_le hsum hy2_lo)

private theorem q1_q2_lower_half :
    let eps := pow2Rat (-50)
    pow2Rat (-1) ≤ (7 : Rat) / (8 + eps) ∧
    pow2Rat (-1) ≤ (7 + eps) / (8 + 2 * eps) := by
  dsimp only
  have heps_pos : 0 < pow2Rat (-50) := pow2Rat_pos (-50)
  have hd1_pos : (0 : Rat) < 8 + pow2Rat (-50) :=
    rat_lt_trans (rat_zero_lt_nat (n := 8) (by decide))
      (by have hs := (Rat.add_lt_add_left (c := (8 : Rat))).mpr heps_pos; rwa [Rat.add_zero] at hs)
  have hd2_pos : (0 : Rat) < 8 + 2 * pow2Rat (-50) :=
    rat_lt_trans (rat_zero_lt_nat (n := 8) (by decide))
      (by have hs := (Rat.add_lt_add_left (c := (8 : Rat))).mpr (Rat.mul_pos (rat_zero_lt_nat (n := 2) (by decide)) heps_pos); rwa [Rat.add_zero] at hs)
  constructor
  · rw [show pow2Rat (-1) = (1 : Rat) / ((2 : Nat) : Rat) by exact half_eq_pow2.symm,
        rat_div_le_div_iff_mul_le (rat_zero_lt_nat (n := 2) (by decide)) hd1_pos, Rat.one_mul,
        show ((2 : Nat) : Rat) = 2 from rfl, rat_seven_mul_two]
    have hlt : pow2Rat (-50) < 1 := by
      have := pow2Rat_lt_of_lt (by omega : (-50 : Int) < 0)
      rwa [pow2Rat_0_eq] at this
    exact Rat.le_of_lt
      (rat_lt_trans
        (by have ha := (Rat.add_lt_add_left (c := (8 : Rat))).mpr hlt; rwa [rat_eight_add_one] at ha)
        (Rat.natCast_lt_natCast.mpr (by decide : 9 < 14)))
  · rw [show pow2Rat (-1) = (1 : Rat) / ((2 : Nat) : Rat) by exact half_eq_pow2.symm,
        rat_div_le_div_iff_mul_le (rat_zero_lt_nat (n := 2) (by decide)) hd2_pos, Rat.one_mul,
        show ((2 : Nat) : Rat) = 2 from rfl,
        Rat.add_mul 7 (pow2Rat (-50)) 2, rat_seven_mul_two, Rat.mul_comm (pow2Rat (-50)) 2]
    exact (Rat.add_le_add_right).mpr (Rat.natCast_le_natCast.mpr (by decide : 8 ≤ 14))

theorem fBoostB128_strict_monotone_on_b64_counterexample :
    let q1 : Rat := 7 / (8 + pow2Rat (-50))
    let q2 : Rat := (7 + pow2Rat (-50)) / (8 + 2 * pow2Rat (-50))
    (roundRatRNE128 q1).IsFiniteNormal →
    (roundRatRNE128 q2).IsFiniteNormal →
    (roundRatRNE128 q1).toRat < (roundRatRNE128 q2).toRat := by
  dsimp only
  intro hf1 hf2
  obtain ⟨hh1, hh2⟩ := q1_q2_lower_half
  have h1_nn : 0 ≤ (7 : Rat) / (8 + pow2Rat (-50)) := Rat.le_trans (pow2Rat_nonneg (-1)) hh1
  have h2_nn : 0 ≤ (7 + pow2Rat (-50)) / (8 + 2 * pow2Rat (-50)) := Rat.le_trans (pow2Rat_nonneg (-1)) hh2
  have hb1 := roundRatRNE128_rel_bound _ (Or.inr (by
    rw [rat_abs_of_nonneg h1_nn]
    exact Rat.le_trans (pow2Rat_le_of_le (by omega : (-16382 : Int) ≤ -1)) hh1)) hf1
  have hb2 := roundRatRNE128_rel_bound _ (Or.inr (by
    rw [rat_abs_of_nonneg h2_nn]
    exact Rat.le_trans (pow2Rat_le_of_le (by omega : (-16382 : Int) ≤ -1)) hh2)) hf2
  rw [rat_abs_of_nonneg h1_nn] at hb1
  rw [rat_abs_of_nonneg h2_nn] at hb2
  exact fBoost_strict_monotone_of_unit_roundoff_le
    (u := unit_roundoff_128)
    (by rw [unit_roundoff_128_eq_pow2]; exact pow2Rat_le_of_le (by omega))
    hb1 hb2

theorem fBoostB256_strict_monotone_on_b64_counterexample :
    let q1 : Rat := 7 / (8 + pow2Rat (-50))
    let q2 : Rat := (7 + pow2Rat (-50)) / (8 + 2 * pow2Rat (-50))
    (roundRatRNE256 q1).IsFiniteNormal →
    (roundRatRNE256 q2).IsFiniteNormal →
    (roundRatRNE256 q1).toRat < (roundRatRNE256 q2).toRat := by
  dsimp only
  intro hf1 hf2
  obtain ⟨hh1, hh2⟩ := q1_q2_lower_half
  have h1_nn : 0 ≤ (7 : Rat) / (8 + pow2Rat (-50)) := Rat.le_trans (pow2Rat_nonneg (-1)) hh1
  have h2_nn : 0 ≤ (7 + pow2Rat (-50)) / (8 + 2 * pow2Rat (-50)) := Rat.le_trans (pow2Rat_nonneg (-1)) hh2
  have hb1 := roundRatRNE256_rel_bound _ (Or.inr (by
    rw [rat_abs_of_nonneg h1_nn]
    exact Rat.le_trans (pow2Rat_le_of_le (by omega : (-262142 : Int) ≤ -1)) hh1)) hf1
  have hb2 := roundRatRNE256_rel_bound _ (Or.inr (by
    rw [rat_abs_of_nonneg h2_nn]
    exact Rat.le_trans (pow2Rat_le_of_le (by omega : (-262142 : Int) ≤ -1)) hh2)) hf2
  rw [rat_abs_of_nonneg h1_nn] at hb1
  rw [rat_abs_of_nonneg h2_nn] at hb2
  exact fBoost_strict_monotone_of_unit_roundoff_le
    (u := unit_roundoff_256)
    (by rw [unit_roundoff_256_eq_pow2]; exact pow2Rat_le_of_le (by omega))
    hb1 hb2

-- ============================================================================
-- §5. Rump (1988) Exact Rational Identity & Precision Threshold
-- ============================================================================

def rump1988R (a b : Rat) : Rat :=
  (1335 / 4) * b ^ 6 +
  a ^ 2 * (11 * a ^ 2 * b ^ 2 - b ^ 6 - 121 * b ^ 4 - 2) +
  (11 / 2) * b ^ 8 +
  a / (2 * b)

private theorem rump1988_int_identity :
    let a : Int := 77617
    let b : Int := 33096
    let poly : Int := 1335 * (b ^ 6 / 4) +
      a ^ 2 * (11 * a ^ 2 * b ^ 2 - b ^ 6 - 121 * b ^ 4 - 2) +
      11 * (b ^ 8 / 2)
    poly * (2 * b) + a = -54767 := by
  decide

theorem rump1988_exact_value :
    rump1988R 77617 33096 = (-54767 : Rat) / 66192 ∧
    rump1988R 77617 33096 < 0 := by
  let a : Int := 77617
  let b : Int := 33096
  have hb6_div : b ^ 6 = 4 * (b ^ 6 / 4) := by decide
  have hb8_div : b ^ 8 = 2 * (b ^ 8 / 2) := by decide
  have ht1 : ((1335 : Rat) / 4) * (b : Rat) ^ 6 = ((1335 * (b ^ 6 / 4) : Int) : Rat) := by
    have hpow : (b : Rat) ^ 6 = ((b ^ 6 : Int) : Rat) := by
      have : ∀ n : Nat, (b : Rat) ^ n = ((b ^ n : Int) : Rat) := fun n => by
        induction n with
        | zero => rfl
        | succ k ih => rw [Rat.pow_succ, ih, Int.pow_succ, Rat.intCast_mul]
      exact this 6
    rw [hpow]
    conv => lhs; rw [hb6_div]
    rw [Rat.intCast_mul, Rat.intCast_mul,
        show ((4 : Int) : Rat) = (4 : Rat) from rfl,
        Rat.div_def, Rat.mul_assoc, ← Rat.mul_assoc ((4 : Rat)⁻¹) 4,
        Rat.inv_mul_cancel (4 : Rat) (by decide), Rat.one_mul,
        show ((1335 : Int) : Rat) = (1335 : Rat) from rfl]
  have ht3 : ((11 : Rat) / 2) * (b : Rat) ^ 8 = ((11 * (b ^ 8 / 2) : Int) : Rat) := by
    have hpow : (b : Rat) ^ 8 = ((b ^ 8 : Int) : Rat) := by
      have : ∀ n : Nat, (b : Rat) ^ n = ((b ^ n : Int) : Rat) := fun n => by
        induction n with
        | zero => rfl
        | succ k ih => rw [Rat.pow_succ, ih, Int.pow_succ, Rat.intCast_mul]
      exact this 8
    rw [hpow]
    conv => lhs; rw [hb8_div]
    rw [Rat.intCast_mul, Rat.intCast_mul,
        show ((2 : Int) : Rat) = (2 : Rat) from rfl,
        Rat.div_def, Rat.mul_assoc, ← Rat.mul_assoc ((2 : Rat)⁻¹) 2,
        Rat.inv_mul_cancel (2 : Rat) (by decide), Rat.one_mul,
        show ((11 : Int) : Rat) = (11 : Rat) from rfl]
  have hpow_int : ∀ (x : Int) (n : Nat), (x : Rat) ^ n = ((x ^ n : Int) : Rat) := fun x n => by
    induction n with
    | zero => rfl
    | succ k ih => rw [Rat.pow_succ, ih, Int.pow_succ, Rat.intCast_mul]
  have ht2 : (a : Rat) ^ 2 * (11 * (a : Rat) ^ 2 * (b : Rat) ^ 2 - (b : Rat) ^ 6 - 121 * (b : Rat) ^ 4 - 2) =
      ((a ^ 2 * (11 * a ^ 2 * b ^ 2 - b ^ 6 - 121 * b ^ 4 - 2) : Int) : Rat) := by
    simp only [hpow_int, ← Rat.intCast_ofNat, ← Rat.intCast_mul, ← Rat.intCast_sub]
  let poly : Int := 1335 * (b ^ 6 / 4) +
    a ^ 2 * (11 * a ^ 2 * b ^ 2 - b ^ 6 - 121 * b ^ 4 - 2) +
    11 * (b ^ 8 / 2)
  have hsum : rump1988R 77617 33096 = (poly : Rat) + (a : Rat) / (2 * (b : Rat)) := by
    unfold rump1988R
    rw [show (77617 : Rat) = (a : Rat) from rfl, show (33096 : Rat) = (b : Rat) from rfl,
        ht1, ht2, ht3]
    dsimp [poly]
    simp only [← Rat.intCast_add]
  have hval : rump1988R 77617 33096 = (-54767 : Rat) / 66192 := by
    rw [hsum]
    have hd_pos : (0 : Rat) < 66192 := rat_zero_lt_nat (n := 66192) (by decide)
    have hd_ne : (66192 : Rat) ≠ 0 := Rat.ne_of_gt hd_pos
    have h2b : 2 * (b : Rat) = 66192 := by
      change ((2 : Int) : Rat) * ((33096 : Int) : Rat) = ((66192 : Int) : Rat)
      rw [← Rat.intCast_mul]; rfl
    rw [h2b]
    have hmul : ((poly : Rat) + (a : Rat) / 66192) * 66192 = (-54767 : Rat) := by
      rw [Rat.add_mul, Rat.div_mul_cancel hd_ne,
          show (66192 : Rat) = ((2 * b : Int) : Rat) from by decide,
          ← Rat.intCast_mul, ← Rat.intCast_add]
      have hid := rump1988_int_identity
      dsimp only [a, b, poly] at hid ⊢
      rw [hid]
      rfl
    calc (poly : Rat) + (a : Rat) / 66192
        = (((poly : Rat) + (a : Rat) / 66192) * 66192) / 66192 := by rw [Rat.mul_div_cancel hd_ne]
      _ = (-54767 : Rat) / 66192 := by rw [hmul]
  refine ⟨hval, ?_⟩
  rw [hval, Rat.div_def]
  have hneg : (-54767 : Rat) < 0 := Rat.intCast_neg_iff.mpr (by decide : (-54767 : Int) < 0)
  exact (Rat.mul_neg_iff_of_pos_right (Rat.inv_pos.mpr (rat_zero_lt_nat (n := 66192) (by decide)))).mpr hneg

theorem rump1988_cancelland_exceeds_f128_fits_f256 :
    let term3 : Rat := (11 / 2) * (33096 : Rat) ^ 8
    pow2Rat 122 < term3 ∧ term3 < pow2Rat 123 ∧
    pow2Rat 113 < term3 ∧ term3 < pow2Rat 237 := by
  dsimp only
  have hpow8 : (33096 : Rat) ^ 8 = ((33096 ^ 8 : Nat) : Rat) := by
    have : ∀ n : Nat, ((33096 : Nat) : Rat) ^ n = ((33096 ^ n : Nat) : Rat) := fun n => by
      induction n with
      | zero => rfl
      | succ k ih => rw [Rat.pow_succ, ih, Nat.pow_succ, Rat.natCast_mul]
    exact this 8
  have hnat1 : 2 ^ 122 * 2 < 11 * 33096 ^ 8 := by decide
  have hnat2 : 11 * 33096 ^ 8 < 2 ^ 123 * 2 := by decide
  have h1 : pow2Rat 122 < (11 / 2) * (33096 : Rat) ^ 8 := by
    have h122 : pow2Rat 122 = ((2 ^ 122 : Nat) : Rat) := (two_pow_eq_pow2Rat 122).symm
    have hlhs : ((11 : Rat) / 2) * ((33096 ^ 8 : Nat) : Rat) = ((11 * 33096 ^ 8 : Nat) : Rat) / 2 := by
      rw [Rat.div_def, Rat.div_def, Rat.mul_assoc (11 : Rat),
          Rat.mul_comm ((2 : Rat)⁻¹) ((33096 ^ 8 : Nat) : Rat),
          ← Rat.mul_assoc (11 : Rat), Rat.natCast_mul,
          show (11 : Rat) = ((11 : Nat) : Rat) from rfl]
    rw [h122, hpow8, hlhs]
    have hmul := Rat.mul_lt_mul_of_pos_right (Rat.natCast_lt_natCast.mpr hnat1)
      (Rat.inv_pos.mpr (rat_zero_lt_nat (n := 2) (by decide)))
    rw [Rat.natCast_mul (2 ^ 122) 2, show ((2 : Nat) : Rat) = 2 from rfl,
        Rat.mul_assoc, Rat.mul_inv_cancel (2 : Rat) (by decide), Rat.mul_one, ← Rat.div_def] at hmul
    exact hmul
  have h2 : (11 / 2) * (33096 : Rat) ^ 8 < pow2Rat 123 := by
    have h123 : pow2Rat 123 = ((2 ^ 123 : Nat) : Rat) := (two_pow_eq_pow2Rat 123).symm
    have hlhs : ((11 : Rat) / 2) * ((33096 ^ 8 : Nat) : Rat) = ((11 * 33096 ^ 8 : Nat) : Rat) / 2 := by
      rw [Rat.div_def, Rat.div_def, Rat.mul_assoc (11 : Rat),
          Rat.mul_comm ((2 : Rat)⁻¹) ((33096 ^ 8 : Nat) : Rat),
          ← Rat.mul_assoc (11 : Rat), Rat.natCast_mul,
          show (11 : Rat) = ((11 : Nat) : Rat) from rfl]
    rw [h123, hpow8, hlhs]
    have hmul := Rat.mul_lt_mul_of_pos_right (Rat.natCast_lt_natCast.mpr hnat2)
      (Rat.inv_pos.mpr (rat_zero_lt_nat (n := 2) (by decide)))
    rw [Rat.natCast_mul (2 ^ 123) 2, show ((2 : Nat) : Rat) = 2 from rfl,
        Rat.mul_assoc, Rat.mul_inv_cancel (2 : Rat) (by decide), Rat.mul_one, ← Rat.div_def] at hmul
    exact hmul
  exact ⟨h1, h2,
    rat_lt_trans (pow2Rat_lt_of_lt (by omega)) h1,
    rat_lt_trans h2 (pow2Rat_lt_of_lt (by omega))⟩

-- ============================================================================
-- §6. EISA Triad `(val, err, u)` Soundness & Non-Conflation Theorems
-- ============================================================================

/-- Epistemic EISA triad keeping value, numerical error bound, and physical
    GUM standard uncertainty as distinct fields (never merged). -/
structure EISATriad where
  val   : Rat
  err   : Rat
  u     : Rat
  h_err : 0 ≤ err
  h_u   : 0 ≤ u

/-- Outer-bracket soundness: if numerical discrepancy `|x_exact - val| ≤ err`
    and physical/statistical discrepancy `|x_true - x_exact| ≤ k * u`, then
    `x_true ∈ [val - (err + k * u), val + (err + k * u)]`. -/
theorem eisa_outer_bracket_sound (t : EISATriad) {x_exact x_true k : Rat}
    (h_num : rat_abs (x_exact - t.val) ≤ t.err)
    (h_phys : rat_abs (x_true - x_exact) ≤ k * t.u) :
    t.val - (t.err + k * t.u) ≤ x_true ∧ x_true ≤ t.val + (t.err + k * t.u) := by
  have hsplit : x_true - t.val = (x_true - x_exact) + (x_exact - t.val) := by
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg,
        Rat.add_assoc, ← Rat.add_assoc (-x_exact) x_exact (-t.val),
        Rat.neg_add_cancel, Rat.zero_add]
  have htri : rat_abs (x_true - t.val) ≤ t.err + k * t.u := by
    rw [hsplit]
    exact Rat.le_trans (rat_abs_triangle _ _)
      (by rw [Rat.add_comm t.err (k * t.u)]; exact rat_add_le_add h_phys h_num)
  exact rat_abs_sub_le_iff.mp htri

/-- Additive propagation soundness: deterministic triangle inequality for `err`
    paired with uncorrelated GUM variance additivity `u_c^2 = u_a^2 + u_b^2`. -/
theorem eisa_add_propagation_sound
    (a b : EISATriad) {xa xb u_c : Rat}
    (ha_num : rat_abs (xa - a.val) ≤ a.err)
    (hb_num : rat_abs (xb - b.val) ≤ b.err)
    (hu_add : u_c * u_c = a.u * a.u + b.u * b.u) :
    rat_abs ((xa + xb) - (a.val + b.val)) ≤ a.err + b.err ∧
    u_c * u_c = a.u * a.u + b.u * b.u := by
  constructor
  · have heq : (xa + xb) - (a.val + b.val) = (xa - a.val) + (xb - b.val) := by
      rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.neg_add,
          Rat.add_assoc xa xb (-a.val + -b.val),
          Rat.add_comm xb (-a.val + -b.val),
          Rat.add_assoc (-a.val) (-b.val) xb,
          Rat.add_comm (-b.val) xb,
          ← Rat.add_assoc xa (-a.val)]
    rw [heq]
    exact Rat.le_trans (rat_abs_triangle _ _) (rat_add_le_add ha_num hb_num)
  · exact hu_add

/-- Non-conflation theorem: merging `err` and `k * u` into a single half-width
    renders a precision-limited run `(val, δ, 0)` (fixed by widening float
    precision) indistinguishable from a measurement-limited run `(val, 0, δ/k)`
    (unaffected by float precision). -/
theorem eisa_conflation_destroys_regime_identifiability
    (val δ k : Rat) (hδ : 0 < δ) (hk : 0 < k) :
    let t_prec : EISATriad := ⟨val, δ, 0, Rat.le_of_lt hδ, Rat.le_refl⟩
    let t_meas : EISATriad := ⟨val, 0, δ / k, Rat.le_refl,
      Rat.mul_nonneg (Rat.le_of_lt hδ) (Rat.le_of_lt (Rat.inv_pos.mpr hk))⟩
    t_prec ≠ t_meas ∧
    (t_prec.err + k * t_prec.u) = (t_meas.err + k * t_meas.u) ∧
    (t_prec.val - (t_prec.err + k * t_prec.u), t_prec.val + (t_prec.err + k * t_prec.u)) =
    (t_meas.val - (t_meas.err + k * t_meas.u), t_meas.val + (t_meas.err + k * t_meas.u)) := by
  dsimp only
  have hmerge : δ + k * 0 = 0 + k * (δ / k) := by
    rw [Rat.mul_zero, Rat.add_zero, Rat.zero_add, Rat.mul_comm k (δ / k),
        Rat.div_mul_cancel (Rat.ne_of_gt hk)]
  refine ⟨?_, hmerge, by rw [hmerge]⟩
  intro heq
  have herr : δ = 0 := congrArg EISATriad.err heq
  rw [herr] at hδ
  exact Rat.lt_irrefl hδ

end Sounio.WideFloatEISA
