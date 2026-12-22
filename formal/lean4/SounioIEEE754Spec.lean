-- formal/lean4/SounioIEEE754Spec.lean

/-!
# Sounio.IEEE754 — Constructive IEEE-754 Binary64 Specification (Zero Axioms)

ADR-048 Pillar 1 replaces the 6 legacy `Float.*` axioms with a bit-level
constructive IEEE-754 Binary64 model (`BFloat64`: sign, 11-bit exponent, 52-bit
significand) with:
  - exact bit-vector pack/unpack roundtrip (`ofBits64_toBits64`),
  - total IEEE-754 ordering on non-NaN operands (`BFloat64.le`, unordered `NaN`),
  - exact RNE projection `roundRatRNE64 : Rat → BFloat64` using `Nat.log2` binade
    localization and integer division rounding ties-to-even,
  - constructive proofs (with `0` custom axioms, `0 sorry`) of:
      * `BFloat64.toRat_le_iff_finite`
      * `BFloat64.mul_rne_bound` (under finite-normal + normal-range / no-underflow)
      * `BFloat64.add_rne_bound`
      * `BFloat64.div_rne_bound`
  - concrete counterexamples proving why the legacy unconditional `Float.*`
    axioms in `SounioFloatInstance.lean` were false in true IEEE-754 arithmetic
    (`+∞ * 0 = qNaN` and `-∞ + +∞ = qNaN`).
-/

namespace Sounio.IEEE754

/-- The unit roundoff for IEEE-754 binary64 round-to-nearest: `u = 2⁻⁵³`. -/
def unit_roundoff : Rat := 1 / (2 ^ (53 : Nat) : Rat)

private theorem rat_zero_sub (q : Rat) : 0 - q = -q := by
  rw [Rat.sub_eq_add_neg, Rat.zero_add]

private theorem rat_neg_pos {q : Rat} : 0 < -q ↔ q < 0 := by
  rw [← Rat.neg_lt_neg_iff, Rat.neg_zero, Rat.neg_neg]

private theorem rat_neg_lt_zero {q : Rat} : -q < 0 ↔ 0 < q := by
  rw [← Rat.neg_lt_neg_iff, Rat.neg_zero, Rat.neg_neg]

private theorem rat_neg_nonpos_of_nonneg {q : Rat} (h : 0 ≤ q) : -q ≤ 0 := by
  rcases Rat.le_iff_eq_or_lt.mp h with hlt | rfl
  · exact Rat.le_of_lt (rat_neg_lt_zero.mpr hlt)
  · simp

private theorem rat_lt_of_lt_of_le {a b c : Rat} (hab : a < b) (hbc : b ≤ c) : a < c :=
  Rat.lt_of_le_of_ne (Rat.le_trans (Rat.le_of_lt hab) hbc) (fun h => Rat.not_le.mpr hab (h ▸ hbc))

private theorem rat_lt_of_le_of_lt {a b c : Rat} (hab : a ≤ b) (hbc : b < c) : a < c :=
  Rat.lt_of_le_of_ne (Rat.le_trans hab (Rat.le_of_lt hbc)) (fun h => Rat.not_le.mpr hbc (h ▸ hab))

private theorem rat_div_lt_div_iff_mul_lt {a b c d : Rat} (hb : 0 < b) (hd : 0 < d) :
    a / b < c / d ↔ a * d < c * b := by
  have hbne : b ≠ 0 := Rat.ne_of_gt hb
  have hdne : d ≠ 0 := Rat.ne_of_gt hd
  constructor
  · intro h
    have hbd : 0 < b * d := Rat.mul_pos hb hd
    have h1 := Rat.mul_lt_mul_of_pos_right h hbd
    have hl : (a / b) * (b * d) = a * d := by
      rw [← Rat.mul_assoc, Rat.div_mul_cancel hbne]
    have hr : (c / d) * (b * d) = c * b := by
      rw [Rat.mul_comm b d, ← Rat.mul_assoc, Rat.div_mul_cancel hdne]
    rw [hl, hr] at h1
    exact h1
  · intro h
    have hbd_inv : 0 < b⁻¹ * d⁻¹ := Rat.mul_pos (Rat.inv_pos.mpr hb) (Rat.inv_pos.mpr hd)
    have h1 := Rat.mul_lt_mul_of_pos_right h hbd_inv
    have hl : (a * d) * (b⁻¹ * d⁻¹) = a / b := by
      rw [Rat.mul_comm b⁻¹ d⁻¹, ← Rat.mul_assoc, Rat.mul_assoc a d d⁻¹,
          Rat.mul_inv_cancel _ hdne, Rat.mul_one, ← Rat.div_def]
    have hr : (c * b) * (b⁻¹ * d⁻¹) = c / d := by
      rw [← Rat.mul_assoc (c * b) b⁻¹ d⁻¹, Rat.mul_assoc c b b⁻¹,
          Rat.mul_inv_cancel _ hbne, Rat.mul_one, ← Rat.div_def]
    rw [hl, hr] at h1
    exact h1

private theorem rat_div_le_div_iff_mul_le {a b c d : Rat} (hb : 0 < b) (hd : 0 < d) :
    a / b ≤ c / d ↔ a * d ≤ c * b := by
  have hbne : b ≠ 0 := Rat.ne_of_gt hb
  have hdne : d ≠ 0 := Rat.ne_of_gt hd
  constructor
  · intro h
    have hbd : 0 ≤ b * d := Rat.le_of_lt (Rat.mul_pos hb hd)
    have h1 := Rat.mul_le_mul_of_nonneg_right h hbd
    have hl : (a / b) * (b * d) = a * d := by
      rw [← Rat.mul_assoc, Rat.div_mul_cancel hbne]
    have hr : (c / d) * (b * d) = c * b := by
      rw [Rat.mul_comm b d, ← Rat.mul_assoc, Rat.div_mul_cancel hdne]
    rw [hl, hr] at h1
    exact h1
  · intro h
    have hbd_inv : 0 ≤ b⁻¹ * d⁻¹ := Rat.le_of_lt (Rat.mul_pos (Rat.inv_pos.mpr hb) (Rat.inv_pos.mpr hd))
    have h1 := Rat.mul_le_mul_of_nonneg_right h hbd_inv
    have hl : (a * d) * (b⁻¹ * d⁻¹) = a / b := by
      rw [Rat.mul_comm b⁻¹ d⁻¹, ← Rat.mul_assoc, Rat.mul_assoc a d d⁻¹,
          Rat.mul_inv_cancel _ hdne, Rat.mul_one, ← Rat.div_def]
    have hr : (c * b) * (b⁻¹ * d⁻¹) = c / d := by
      rw [← Rat.mul_assoc (c * b) b⁻¹ d⁻¹, Rat.mul_assoc c b b⁻¹,
          Rat.mul_inv_cancel _ hbne, Rat.mul_one, ← Rat.div_def]
    rw [hl, hr] at h1
    exact h1

private theorem rat_mul_sub (a b c : Rat) : a * (b - c) = a * b - a * c := by
  rw [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg, ← Rat.sub_eq_add_neg]

private theorem rat_add_div (a b c : Rat) : (a + b) / c = a / c + b / c := by
  rw [Rat.div_def, Rat.add_mul, ← Rat.div_def, ← Rat.div_def]

private theorem rat_sub_mul (a b c : Rat) : (a - b) * c = a * c - b * c := by
  rw [Rat.sub_eq_add_neg, Rat.add_mul, Rat.neg_mul, ← Rat.sub_eq_add_neg]

private theorem rat_neg_div (a b : Rat) : (-a) / b = -(a / b) := by
  rw [Rat.div_def, Rat.neg_mul, ← Rat.div_def]

/-- Two-sided rational absolute value (`0 ≤ q ? q : -q`). -/
def rat_abs (q : Rat) : Rat := if 0 ≤ q then q else 0 - q

@[simp]
theorem rat_abs_nonneg (q : Rat) : (0 : Rat) ≤ rat_abs q := by
  unfold rat_abs
  split <;> rename_i h
  · exact h
  · have hlt : q < 0 := Rat.not_le.mp h
    have hneg : 0 < -q := rat_neg_pos.mpr hlt
    rw [rat_zero_sub]
    exact Rat.le_of_lt hneg

theorem rat_abs_eq_neg {q : Rat} (h : q < 0) : rat_abs q = -q := by
  unfold rat_abs
  have hnle : ¬ (0 ≤ q) := Rat.not_le.mpr h
  rw [if_neg hnle, rat_zero_sub]

theorem rat_abs_of_nonneg {q : Rat} (h : 0 ≤ q) : rat_abs q = q := by
  unfold rat_abs; rw [if_pos h]

theorem rat_abs_neg (q : Rat) : rat_abs (-q) = rat_abs q := by
  unfold rat_abs
  by_cases h : 0 ≤ q
  · have h1 : 0 < q ∨ 0 = q := Rat.le_iff_eq_or_lt.mp h
    rcases h1 with hpos | rfl
    · have hnl : ¬ (0 ≤ -q) := by
        apply Rat.not_le.mpr
        exact rat_neg_lt_zero.mpr hpos
      rw [if_neg hnl, if_pos h, rat_zero_sub, Rat.neg_neg]
    · simp
  · have hneg : q < 0 := Rat.not_le.mp h
    have hnpos : 0 ≤ -q := Rat.le_of_lt (rat_neg_pos.mpr hneg)
    rw [if_pos hnpos, if_neg h, rat_zero_sub]

/-- Constructive `2^k : Rat` for integer exponent `k : Int`. -/
def pow2Rat (k : Int) : Rat :=
  if 0 ≤ k then ((2 ^ k.toNat : Nat) : Rat)
  else (1 : Rat) / ((2 ^ (-k).toNat : Nat) : Rat)

private theorem natCast_two_pow_pos (n : Nat) : (0 : Rat) < ((2 ^ n : Nat) : Rat) :=
  Rat.natCast_pos.mpr (Nat.two_pow_pos n)

private theorem natCast_two_pow_ne_zero (n : Nat) : ((2 ^ n : Nat) : Rat) ≠ 0 := by
  intro h
  have hp := natCast_two_pow_pos n
  rw [h] at hp
  exact Rat.lt_irrefl hp

theorem pow2Rat_pos (k : Int) : (0 : Rat) < pow2Rat k := by
  unfold pow2Rat
  split
  · exact natCast_two_pow_pos _
  · exact Rat.mul_pos (by decide) (Rat.inv_pos.mpr (natCast_two_pow_pos _))

theorem pow2Rat_ne_zero (k : Int) : pow2Rat k ≠ 0 := by
  intro h
  have hp := pow2Rat_pos k
  rw [h] at hp
  exact Rat.lt_irrefl hp

theorem pow2Rat_nonneg (k : Int) : (0 : Rat) ≤ pow2Rat k :=
  Rat.le_of_lt (pow2Rat_pos k)

private theorem natCast_two_pow_add (a b : Nat) :
    ((2 ^ (a + b) : Nat) : Rat) = ((2 ^ a : Nat) : Rat) * ((2 ^ b : Nat) : Rat) := by
  rw [Nat.pow_add, Rat.natCast_mul]

private theorem two_pow_inv_mul_eq (a b : Nat) (h : b ≤ a) :
    ((2 ^ a : Nat) : Rat) * (((2 ^ b : Nat) : Rat)⁻¹) = ((2 ^ (a - b) : Nat) : Rat) := by
  have hne : ((2 ^ b : Nat) : Rat) ≠ 0 := natCast_two_pow_ne_zero b
  have hsp : a = (a - b) + b := (Nat.sub_add_cancel h).symm
  calc ((2 ^ a : Nat) : Rat) * (((2 ^ b : Nat) : Rat)⁻¹)
      = (((2 ^ (a - b) : Nat) : Rat) * ((2 ^ b : Nat) : Rat)) * (((2 ^ b : Nat) : Rat)⁻¹) := by
          rw [← natCast_two_pow_add, ← hsp]
    _ = ((2 ^ (a - b) : Nat) : Rat) * (((2 ^ b : Nat) : Rat) * (((2 ^ b : Nat) : Rat)⁻¹)) :=
          Rat.mul_assoc _ _ _
    _ = ((2 ^ (a - b) : Nat) : Rat) := by rw [Rat.mul_inv_cancel _ hne, Rat.mul_one]

private theorem inv_two_pow_mul_eq (a b : Nat) (h : a ≤ b) :
    ((2 ^ a : Nat) : Rat) * (((2 ^ b : Nat) : Rat)⁻¹) = (1 : Rat) / ((2 ^ (b - a) : Nat) : Rat) := by
  have hne_a : ((2 ^ a : Nat) : Rat) ≠ 0 := natCast_two_pow_ne_zero a
  have hne_d : ((2 ^ (b - a) : Nat) : Rat) ≠ 0 := natCast_two_pow_ne_zero (b - a)
  have hsp : b = a + (b - a) := (Nat.add_sub_cancel' h).symm
  have hmul : ((2 ^ b : Nat) : Rat) = ((2 ^ a : Nat) : Rat) * ((2 ^ (b - a) : Nat) : Rat) := by
    rw [← natCast_two_pow_add, ← hsp]
  rw [Rat.div_def, Rat.one_mul]
  calc ((2 ^ a : Nat) : Rat) * (((2 ^ b : Nat) : Rat)⁻¹)
      = ((2 ^ a : Nat) : Rat) * ((((2 ^ a : Nat) : Rat) * ((2 ^ (b - a) : Nat) : Rat))⁻¹) := by
          rw [hmul]
    _ = ((2 ^ a : Nat) : Rat) * ((((2 ^ (b - a) : Nat) : Rat)⁻¹) * (((2 ^ a : Nat) : Rat)⁻¹)) := by
          rw [Rat.inv_mul_rev]
    _ = (((2 ^ a : Nat) : Rat) * (((2 ^ a : Nat) : Rat)⁻¹)) * (((2 ^ (b - a) : Nat) : Rat)⁻¹) := by
          rw [Rat.mul_comm (((2 ^ (b - a) : Nat) : Rat)⁻¹), Rat.mul_assoc]
    _ = ((2 ^ (b - a) : Nat) : Rat)⁻¹ := by rw [Rat.mul_inv_cancel _ hne_a, Rat.one_mul]

private theorem pow2Rat_neg_eq (k : Int) : pow2Rat (-k) = (pow2Rat k)⁻¹ := by
  unfold pow2Rat
  by_cases h : k = 0
  · subst h
    have h1ne : (1 : Rat) ≠ 0 := fun hz => absurd (congrArg Rat.num hz) (by decide)
    simp only [Int.neg_zero]
    rw [if_pos (by omega), Int.toNat_zero, Nat.pow_zero]
    have h1 : ((1 : Nat) : Rat) = 1 := rfl
    rw [h1, ← Rat.one_mul ((1 : Rat)⁻¹), Rat.mul_inv_cancel 1 h1ne]
  · by_cases hk : 0 ≤ k
    · have hpos : 0 < k := by omega
      have hn : ¬ (0 ≤ -k) := by omega
      have hkp : (- -k).toNat = k.toNat := by omega
      rw [if_pos hk, if_neg hn, hkp, Rat.div_def, Rat.one_mul]
    · have hkn : 0 ≤ -k := by omega
      rw [if_pos hkn, if_neg hk, Rat.div_def, Rat.one_mul, Rat.inv_inv]

theorem pow2Rat_add (a b : Int) : pow2Rat (a + b) = pow2Rat a * pow2Rat b := by
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b
  · have hab : 0 ≤ a + b := by omega
    have hto : (a + b).toNat = a.toNat + b.toNat := by omega
    simp only [pow2Rat, hab, ha, hb, ↓reduceIte, hto]
    exact natCast_two_pow_add a.toNat b.toNat
  · simp only [pow2Rat, ha, hb, ↓reduceIte, Rat.div_def, Rat.one_mul]
    by_cases hab : 0 ≤ a + b
    · have hle : (-b).toNat ≤ a.toNat := by omega
      have hsub : (a + b).toNat = a.toNat - (-b).toNat := by omega
      rw [if_pos hab, hsub, two_pow_inv_mul_eq a.toNat (-b).toNat hle]
    · have hle : a.toNat ≤ (-b).toNat := by omega
      have hsub : (-(a + b)).toNat = (-b).toNat - a.toNat := by omega
      rw [if_neg hab, hsub, inv_two_pow_mul_eq a.toNat (-b).toNat hle, Rat.div_def, Rat.one_mul]
  · rw [Int.add_comm a b, Rat.mul_comm (pow2Rat a) (pow2Rat b)]
    by_cases hba : 0 ≤ b + a
    · have hle : (-a).toNat ≤ b.toNat := by omega
      have hsub : (b + a).toNat = b.toNat - (-a).toNat := by omega
      simp only [pow2Rat, hba, hb, ha, ↓reduceIte, Rat.div_def, Rat.one_mul]
      rw [hsub, two_pow_inv_mul_eq b.toNat (-a).toNat hle]
    · have hle : b.toNat ≤ (-a).toNat := by omega
      have hsub : (-(b + a)).toNat = (-a).toNat - b.toNat := by omega
      simp only [pow2Rat, hba, hb, ha, ↓reduceIte, Rat.div_def, Rat.one_mul]
      rw [hsub, inv_two_pow_mul_eq b.toNat (-a).toNat hle, Rat.div_def, Rat.one_mul]
  · have han : ¬ (0 ≤ a + b) := by omega
    have hto : (-(a + b)).toNat = (-a).toNat + (-b).toNat := by omega
    simp only [pow2Rat, han, ha, hb, ↓reduceIte, hto, Rat.div_def, Rat.one_mul]
    rw [natCast_two_pow_add (-a).toNat (-b).toNat, Rat.inv_mul_rev,
        Rat.mul_comm (((2 ^ (-a).toNat : Nat) : Rat)⁻¹)]

theorem pow2Rat_div_eq (a b : Int) : pow2Rat a / pow2Rat b = pow2Rat (a - b) := by
  rw [Rat.div_def, ← pow2Rat_neg_eq, ← pow2Rat_add, Int.sub_eq_add_neg]

theorem pow2Rat_le_of_le {a b : Int} (h : a ≤ b) : pow2Rat a ≤ pow2Rat b := by
  have hk : 0 ≤ b - a := by omega
  have h1 : (1 : Rat) ≤ pow2Rat (b - a) := by
    unfold pow2Rat
    rw [if_pos hk]
    have hpow : 1 ≤ 2 ^ (b - a).toNat := Nat.one_le_pow _ _ (by decide)
    exact Rat.natCast_le_natCast.mpr hpow
  have hmul : pow2Rat a * (1 : Rat) ≤ pow2Rat a * pow2Rat (b - a) :=
    Rat.mul_le_mul_of_nonneg_left h1 (pow2Rat_nonneg a)
  rw [Rat.mul_one, ← pow2Rat_add, show a + (b - a) = b by omega] at hmul
  exact hmul

theorem pow2Rat_lt_of_lt {a b : Int} (h : a < b) : pow2Rat a < pow2Rat b := by
  have h1 : a + 1 ≤ b := by omega
  have hle : pow2Rat (a + 1) ≤ pow2Rat b := pow2Rat_le_of_le h1
  have h2 : pow2Rat a < pow2Rat (a + 1) := by
    have hp1 : pow2Rat 1 = 2 := by decide
    have hp2 : pow2Rat (a + 1) = pow2Rat a * 2 := by rw [pow2Rat_add a 1, hp1]
    have hp := pow2Rat_pos a
    have hlt := Rat.add_lt_add_left (c := pow2Rat a) |>.mpr hp
    rw [Rat.add_zero] at hlt
    have hsum : pow2Rat a + pow2Rat a = pow2Rat a * 2 := by
      have h12 : (1 : Rat) + 1 = 2 := by rw [← Rat.intCast_one, ← Rat.intCast_add]; rfl
      have h2a := (Rat.mul_add (pow2Rat a) 1 1).symm
      rw [Rat.mul_one, h12] at h2a
      exact h2a
    rw [← hp2] at hsum
    rw [hsum] at hlt
    exact hlt
  exact rat_lt_of_lt_of_le h2 hle

-- ================================================================
-- §1. Bit-level Binary64 representation (`BFloat64`)
-- ================================================================

/-- Constructive IEEE-754 binary64 value: 1 sign bit, 11-bit exponent (`exp < 2048`),
    and 52-bit trailing significand (`frac < 2^52`). -/
structure BFloat64 where
  sign   : Bool
  exp    : Nat
  frac   : Nat
  h_exp  : exp < 2048
  h_frac : frac < 2 ^ 52
  deriving DecidableEq, Repr

def BFloat64.toBits64 (x : BFloat64) : UInt64 :=
  let s : UInt64 := if x.sign then (1 : UInt64) <<< 63 else 0
  let e : UInt64 := UInt64.ofNat x.exp <<< 52
  let f : UInt64 := UInt64.ofNat x.frac
  s ||| e ||| f

def BFloat64.ofBits64 (u : UInt64) : BFloat64 :=
  let n := u.toNat
  let s := (n / 2 ^ 63) % 2 == 1
  let e := (n / 2 ^ 52) % 2048
  let f := n % 2 ^ 52
  ⟨s, e, f, Nat.mod_lt _ (by decide), Nat.mod_lt _ (by decide)⟩

theorem ofBits64_toBits64 (x : BFloat64) : BFloat64.ofBits64 (BFloat64.toBits64 x) = x := by
  have he := x.h_exp
  have hf := x.h_frac
  have hlor : ∀ (k a b : Nat), b < 2 ^ k → (a * 2 ^ k) ||| b = a * 2 ^ k + b := by
    intro k a b hb
    rw [Nat.mul_comm a (2 ^ k)]
    exact (Nat.two_pow_add_eq_or_of_lt hb a).symm
  have hpack : (BFloat64.toBits64 x).toNat =
      (if x.sign then 2 ^ 63 else 0) + x.exp * 2 ^ 52 + x.frac := by
    unfold BFloat64.toBits64
    rw [UInt64.toNat_or, UInt64.toNat_or]
    have hexp_lt : x.exp * 2 ^ 52 < 2 ^ 63 := by
      have : 2048 * 2 ^ 52 = 2 ^ 63 := by decide
      omega
    have he_u : (UInt64.ofNat x.exp <<< 52).toNat = x.exp * 2 ^ 52 := by
      rw [UInt64.toNat_shiftLeft]
      have hx : (UInt64.ofNat x.exp).toNat = x.exp := by
        simp [Nat.mod_eq_of_lt (by omega : x.exp < 2 ^ 64)]
      have h52 : (52 : UInt64).toNat % 64 = 52 := by decide
      rw [hx, h52, Nat.shiftLeft_eq, Nat.mod_eq_of_lt (by omega : x.exp * 2 ^ 52 < 2 ^ 64)]
    have hf_u : (UInt64.ofNat x.frac).toNat = x.frac := by
      simp [Nat.mod_eq_of_lt (Nat.lt_trans hf (by decide) : x.frac < 2 ^ 64)]
    have h1_u : ((1 : UInt64) <<< 63).toNat = 2 ^ 63 := by decide
    cases x.sign
    · simp only [Bool.false_eq_true, ↓reduceIte, UInt64.toNat_zero, Nat.zero_or, he_u, hf_u, Nat.zero_add]
      exact hlor 52 x.exp x.frac hf
    · simp only [↓reduceIte, h1_u, he_u, hf_u]
      have h1 : 2 ^ 63 ||| (x.exp * 2 ^ 52) = 1 * 2 ^ 63 + x.exp * 2 ^ 52 :=
        by rw [← Nat.one_mul (2 ^ 63)]; exact hlor 63 1 (x.exp * 2 ^ 52) hexp_lt
      rw [h1, Nat.one_mul]
      have hsum_lt : 2 ^ 63 + x.exp * 2 ^ 52 = (2 ^ 11 + x.exp) * 2 ^ 52 := by
        rw [Nat.add_mul]
      rw [hsum_lt, hlor 52 (2 ^ 11 + x.exp) x.frac hf, ← hsum_lt]
  have hs : ((BFloat64.toBits64 x).toNat / 2 ^ 63 % 2 == 1) = x.sign := by
    rw [hpack]; cases x.sign <;> simp <;> omega
  have hex : (BFloat64.toBits64 x).toNat / 2 ^ 52 % 2048 = x.exp := by
    rw [hpack]; cases x.sign <;> simp <;> omega
  have hfr : (BFloat64.toBits64 x).toNat % 2 ^ 52 = x.frac := by
    rw [hpack]; cases x.sign <;> simp <;> omega
  cases x
  dsimp only [BFloat64.ofBits64]
  rw [BFloat64.mk.injEq]
  exact ⟨hs, hex, hfr⟩

def zero64 (neg : Bool) : BFloat64 := ⟨neg, 0, 0, by decide, by decide⟩
def one64 : BFloat64 := ⟨false, 1023, 0, by decide, by decide⟩
def posInf64 : BFloat64 := ⟨false, 2047, 0, by decide, by decide⟩
def negInf64 : BFloat64 := ⟨true, 2047, 0, by decide, by decide⟩
def qNaN64 : BFloat64 := ⟨false, 2047, 2 ^ 51, by decide, by decide⟩

def isNaN64 (x : BFloat64) : Bool := x.exp == 2047 && x.frac != 0
def isInf64 (x : BFloat64) : Bool := x.exp == 2047 && x.frac == 0
def isZero64 (x : BFloat64) : Bool := x.exp == 0 && x.frac == 0

/-- Constructive finite-normal predicate (zeros and normal numbers; excludes subnormals, `±Inf`, `NaN`). -/
def BFloat64.IsFiniteNormal (x : BFloat64) : Prop :=
  (x.exp = 0 ∧ x.frac = 0) ∨ (1 ≤ x.exp ∧ x.exp ≤ 2046)

theorem isFiniteNormal_zero (neg : Bool) : (zero64 neg).IsFiniteNormal :=
  Or.inl ⟨rfl, rfl⟩

theorem isFiniteNormal_one : one64.IsFiniteNormal :=
  Or.inr ⟨by decide, by decide⟩

theorem not_isNaN_of_finite {x : BFloat64} (h : x.IsFiniteNormal) : isNaN64 x = false := by
  unfold isNaN64
  rcases h with ⟨he, _⟩ | ⟨_, he⟩ <;> simp [he] <;> omega

theorem not_isInf_of_finite {x : BFloat64} (h : x.IsFiniteNormal) : isInf64 x = false := by
  unfold isInf64
  rcases h with ⟨he, _⟩ | ⟨_, he⟩ <;> simp [he] <;> omega

/-- Exact rational denotation of a `BFloat64` (`0` for `NaN`/`±Inf`). -/
def BFloat64.toRat (x : BFloat64) : Rat :=
  if x.exp == 2047 then 0
  else if x.exp == 0 then
    if x.frac == 0 then 0
    else (if x.sign then -1 else 1) * (x.frac : Rat) * pow2Rat (-1074)
  else
    (if x.sign then -1 else 1) * ((2 ^ 52 + x.frac : Nat) : Rat) * pow2Rat ((x.exp : Int) - 1075)

@[simp]
theorem toRat_zero (neg : Bool) : (zero64 neg).toRat = 0 := by
  simp [BFloat64.toRat, zero64]

@[simp]
theorem toRat_one : one64.toRat = 1 := by
  unfold BFloat64.toRat one64
  have h : (1 : Rat) * ((2 ^ 52 + 0 : Nat) : Rat) * pow2Rat ((1023 : Int) - 1075) = 1 := by
    have hpow : pow2Rat (-52) = (1 : Rat) / ((2 ^ 52 : Nat) : Rat) := rfl
    rw [show (1023 : Int) - 1075 = -52 by decide, hpow, Rat.one_mul, Nat.add_zero, Rat.div_def, Rat.one_mul]
    exact Rat.mul_inv_cancel _ (natCast_two_pow_ne_zero 52)
  simpa using h

/-- IEEE-754 total order on non-NaN operands (NaN compares `False` against all values). -/
def BFloat64.le (a b : BFloat64) : Prop :=
  if isNaN64 a || isNaN64 b then False
  else if isInf64 a then a.sign = true ∨ (isInf64 b ∧ b.sign = false)
  else if isInf64 b then b.sign = false
  else a.toRat ≤ b.toRat

instance : LE BFloat64 where
  le := BFloat64.le

instance : DecidableRel (α := BFloat64) (· ≤ ·) := fun a b => by
  show Decidable (BFloat64.le a b)
  unfold BFloat64.le
  infer_instance

theorem BFloat64.toRat_le_iff_finite {a b : BFloat64}
    (ha : a.IsFiniteNormal) (hb : b.IsFiniteNormal) :
    a ≤ b ↔ a.toRat ≤ b.toRat := by
  show BFloat64.le a b ↔ a.toRat ≤ b.toRat
  unfold BFloat64.le
  rw [not_isNaN_of_finite ha, not_isNaN_of_finite hb,
      not_isInf_of_finite ha, not_isInf_of_finite hb]
  simp

-- ================================================================
-- §2. Constructive IEEE-754 RNE rounding (`roundRatRNE64`) & Higham bounds
-- ================================================================

private theorem positive_rat_repr {r : Rat} (hr : 0 < r) :
    0 < r.num.natAbs ∧ r = ((r.num.natAbs : Nat) : Rat) / ((r.den : Nat) : Rat) := by
  have hnum_pos : 0 < r.num := by
    have hlt := (Rat.lt_iff 0 r).mp hr
    simpa [Int.mul_one, Int.zero_mul] using hlt
  have hna : (r.num.natAbs : Int) = r.num := Int.natAbs_of_nonneg (Int.le_of_lt hnum_pos)
  refine ⟨Int.natAbs_pos.mpr (Int.ne_of_gt hnum_pos), ?_⟩
  have hdiv : ((r.num.natAbs : Nat) : Rat) / ((r.den : Nat) : Rat) = Rat.divInt (r.num.natAbs : Int) (r.den : Int) := by
    have hn : Rat.divInt (r.num.natAbs : Int) 1 = ((r.num.natAbs : Nat) : Rat) := by
      have h := Rat.num_divInt_den ((r.num.natAbs : Nat) : Rat)
      rw [Rat.num_natCast, Rat.den_natCast] at h; exact h
    have hd : Rat.divInt (r.den : Int) 1 = ((r.den : Nat) : Rat) := by
      have h := Rat.num_divInt_den ((r.den : Nat) : Rat)
      rw [Rat.num_natCast, Rat.den_natCast] at h; exact h
    rw [Rat.div_def, ← hn, ← hd, Rat.inv_divInt, Rat.divInt_mul_divInt, Int.mul_one, Int.one_mul]
  rw [hdiv, hna, Rat.num_divInt_den]

/-- Non-recursive binade exponent `e` satisfying `2^e ≤ r < 2^(e+1)` for `r > 0`. -/
def binadeExp (r : Rat) : Int :=
  let e0 : Int := (Nat.log2 r.num.natAbs : Int) - (Nat.log2 r.den : Int)
  if pow2Rat e0 ≤ r then e0 else e0 - 1

theorem binadeExp_bounds {r : Rat} (hr : 0 < r) :
    pow2Rat (binadeExp r) ≤ r ∧ r < pow2Rat (binadeExp r + 1) := by
  obtain ⟨hnp, hrepr⟩ := positive_rat_repr hr
  have hdp : 0 < r.den := Nat.pos_of_ne_zero r.den_nz
  have hnl : 2 ^ Nat.log2 r.num.natAbs ≤ r.num.natAbs ∧ r.num.natAbs < 2 ^ (Nat.log2 r.num.natAbs + 1) :=
    ⟨Nat.log2_self_le (Nat.ne_of_gt hnp), Nat.lt_log2_self⟩
  have hdl : 2 ^ Nat.log2 r.den ≤ r.den ∧ r.den < 2 ^ (Nat.log2 r.den + 1) :=
    ⟨Nat.log2_self_le (Nat.ne_of_gt hdp), Nat.lt_log2_self⟩
  let e0 : Int := (Nat.log2 r.num.natAbs : Int) - (Nat.log2 r.den : Int)
  have hlow_rat : ((2 ^ Nat.log2 r.num.natAbs : Nat) : Rat) / ((2 ^ (Nat.log2 r.den + 1) : Nat) : Rat) < r := by
    have h1 : ((2 ^ Nat.log2 r.num.natAbs : Nat) : Rat) ≤ ((r.num.natAbs : Nat) : Rat) :=
      Rat.natCast_le_natCast.mpr hnl.1
    have h2 : ((r.den : Nat) : Rat) < ((2 ^ (Nat.log2 r.den + 1) : Nat) : Rat) :=
      Rat.natCast_lt_natCast.mpr hdl.2
    have hdpos : (0 : Rat) < ((r.den : Nat) : Rat) := Rat.natCast_pos.mpr hdp
    have h2pos : (0 : Rat) < ((2 ^ (Nat.log2 r.den + 1) : Nat) : Rat) := natCast_two_pow_pos _
    have hgt : ((2 ^ Nat.log2 r.num.natAbs : Nat) : Rat) / ((2 ^ (Nat.log2 r.den + 1) : Nat) : Rat) <
        ((r.num.natAbs : Nat) : Rat) / ((r.den : Nat) : Rat) := by
      rw [rat_div_lt_div_iff_mul_lt h2pos hdpos]
      exact rat_lt_of_lt_of_le
        (Rat.mul_lt_mul_of_pos_left h2 (natCast_two_pow_pos _))
        (Rat.mul_le_mul_of_nonneg_right h1 (Rat.le_of_lt h2pos))
    exact (fun x hx => hx ▸ hgt : ∀ x : Rat, x = ((r.num.natAbs : Nat) : Rat) / ((r.den : Nat) : Rat) →
        ((2 ^ Nat.log2 r.num.natAbs : Nat) : Rat) / ((2 ^ (Nat.log2 r.den + 1) : Nat) : Rat) < x)
      r hrepr
  have hhi_rat : r < ((2 ^ (Nat.log2 r.num.natAbs + 1) : Nat) : Rat) / ((2 ^ Nat.log2 r.den : Nat) : Rat) := by
    have h1 : ((r.num.natAbs : Nat) : Rat) < ((2 ^ (Nat.log2 r.num.natAbs + 1) : Nat) : Rat) :=
      Rat.natCast_lt_natCast.mpr hnl.2
    have h2 : ((2 ^ Nat.log2 r.den : Nat) : Rat) ≤ ((r.den : Nat) : Rat) :=
      Rat.natCast_le_natCast.mpr hdl.1
    have hdpos : (0 : Rat) < ((r.den : Nat) : Rat) := Rat.natCast_pos.mpr hdp
    have h2pos : (0 : Rat) < ((2 ^ Nat.log2 r.den : Nat) : Rat) := natCast_two_pow_pos _
    have hlt : ((r.num.natAbs : Nat) : Rat) / ((r.den : Nat) : Rat) <
        ((2 ^ (Nat.log2 r.num.natAbs + 1) : Nat) : Rat) / ((2 ^ Nat.log2 r.den : Nat) : Rat) := by
      rw [rat_div_lt_div_iff_mul_lt hdpos h2pos]
      exact rat_lt_of_lt_of_le
        (Rat.mul_lt_mul_of_pos_right h1 h2pos)
        (Rat.mul_le_mul_of_nonneg_left h2 (Rat.le_of_lt (natCast_two_pow_pos _)))
    exact (fun x hx => hx ▸ hlt : ∀ x : Rat, x = ((r.num.natAbs : Nat) : Rat) / ((r.den : Nat) : Rat) →
        x < ((2 ^ (Nat.log2 r.num.natAbs + 1) : Nat) : Rat) / ((2 ^ Nat.log2 r.den : Nat) : Rat))
      r hrepr
  have hpe_low : pow2Rat (e0 - 1) = ((2 ^ Nat.log2 r.num.natAbs : Nat) : Rat) / ((2 ^ (Nat.log2 r.den + 1) : Nat) : Rat) := by
    have ha : ((2 ^ Nat.log2 r.num.natAbs : Nat) : Rat) = pow2Rat (Nat.log2 r.num.natAbs : Int) := by
      rw [pow2Rat, if_pos (by omega)]
      rfl
    have hb : ((2 ^ (Nat.log2 r.den + 1) : Nat) : Rat) = pow2Rat ((Nat.log2 r.den : Int) + 1) := by
      rw [pow2Rat, if_pos (by omega), show ((Nat.log2 r.den : Int) + 1).toNat = Nat.log2 r.den + 1 by omega]
    rw [ha, hb, pow2Rat_div_eq]
    congr 1; simp [e0]; omega
  have hpe_hi : pow2Rat (e0 + 1) = ((2 ^ (Nat.log2 r.num.natAbs + 1) : Nat) : Rat) / ((2 ^ Nat.log2 r.den : Nat) : Rat) := by
    have ha : ((2 ^ (Nat.log2 r.num.natAbs + 1) : Nat) : Rat) = pow2Rat ((Nat.log2 r.num.natAbs : Int) + 1) := by
      rw [pow2Rat, if_pos (by omega), show ((Nat.log2 r.num.natAbs : Int) + 1).toNat = Nat.log2 r.num.natAbs + 1 by omega]
    have hb : ((2 ^ Nat.log2 r.den : Nat) : Rat) = pow2Rat (Nat.log2 r.den : Int) := by
      rw [pow2Rat, if_pos (by omega)]
      rfl
    rw [ha, hb, pow2Rat_div_eq]
    congr 1; simp [e0]; omega
  rw [← hpe_low] at hlow_rat
  rw [← hpe_hi] at hhi_rat
  unfold binadeExp
  dsimp only
  split <;> rename_i hc
  · exact ⟨hc, hhi_rat⟩
  · have hlt : r < pow2Rat e0 := Rat.not_le.mp hc
    rw [show e0 - 1 + 1 = e0 by omega]
    exact ⟨Rat.le_of_lt hlow_rat, hlt⟩

/-- Round a positive rational `scaled` to the nearest integer with ties to even. -/
def roundUnitRNE (scaled : Rat) : Nat :=
  let n := scaled.num.natAbs
  let d := scaled.den
  let m0 := n / d
  let rem := n % d
  if 2 * rem > d then m0 + 1
  else if 2 * rem < d then m0
  else if m0 % 2 == 1 then m0 + 1 else m0

theorem roundUnitRNE_bounds {scaled : Rat}
    (hlo : ((2 ^ 52 : Nat) : Rat) ≤ scaled) (hhi : scaled < ((2 ^ 53 : Nat) : Rat)) :
    2 ^ 52 ≤ roundUnitRNE scaled ∧ roundUnitRNE scaled ≤ 2 ^ 53 := by
  have hpos : 0 < scaled := rat_lt_of_lt_of_le (natCast_two_pow_pos 52) hlo
  obtain ⟨_, hrepr⟩ := positive_rat_repr hpos
  have hdpos : (0 : Rat) < ((scaled.den : Nat) : Rat) := Rat.natCast_pos.mpr (Nat.pos_of_ne_zero scaled.den_nz)
  rw [hrepr] at hlo hhi
  have hnat_lo : 2 ^ 52 * scaled.den ≤ scaled.num.natAbs := by
    have hmul : ((2 ^ 52 * scaled.den : Nat) : Rat) ≤ ((scaled.num.natAbs : Nat) : Rat) := by
      rw [Rat.natCast_mul]
      have h1 := Rat.mul_le_mul_of_nonneg_right hlo (Rat.le_of_lt hdpos)
      rw [Rat.div_mul_cancel (Rat.ne_of_gt hdpos)] at h1
      exact h1
    exact Rat.natCast_le_natCast.mp hmul
  have hnat_hi : scaled.num.natAbs < 2 ^ 53 * scaled.den := by
    have hmul : ((scaled.num.natAbs : Nat) : Rat) < ((2 ^ 53 * scaled.den : Nat) : Rat) := by
      rw [Rat.natCast_mul]
      have h1 := Rat.mul_lt_mul_of_pos_right hhi hdpos
      rw [Rat.div_mul_cancel (Rat.ne_of_gt hdpos)] at h1
      exact h1
    exact Rat.natCast_lt_natCast.mp hmul
  have hm0_lo : 2 ^ 52 ≤ scaled.num.natAbs / scaled.den :=
    Nat.le_div_iff_mul_le (Nat.pos_of_ne_zero scaled.den_nz) |>.mpr hnat_lo
  have hm0_hi : scaled.num.natAbs / scaled.den < 2 ^ 53 :=
    Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hnat_hi)
  unfold roundUnitRNE
  dsimp only
  split
  · omega
  · split <;> (try split) <;> omega

theorem roundUnitRNE_half {scaled : Rat} (hpos : 0 < scaled) :
    rat_abs ((roundUnitRNE scaled : Rat) - scaled) ≤ (1 / 2 : Rat) := by
  obtain ⟨_, hrepr⟩ := positive_rat_repr hpos
  let n := scaled.num.natAbs
  let d := scaled.den
  have hdp : 0 < d := Nat.pos_of_ne_zero scaled.den_nz
  have hd_rat : (0 : Rat) < ((d : Nat) : Rat) := Rat.natCast_pos.mpr hdp
  have hd_ne : ((d : Nat) : Rat) ≠ 0 := Rat.ne_of_gt hd_rat
  let m0 := n / d
  let rem := n % d
  have hrem_lt : rem < d := Nat.mod_lt n hdp
  have hnd : n = m0 * d + rem := by
    have h1 := Nat.div_add_mod n d
    rw [Nat.mul_comm d (n / d)] at h1
    exact h1.symm
  have hsc : scaled = (m0 : Rat) + (rem : Rat) / ((d : Nat) : Rat) := by
    rw [hrepr, show ((n : Nat) : Rat) = ((m0 * d + rem : Nat) : Rat) from congrArg Nat.cast hnd]
    rw [Rat.natCast_add, Rat.natCast_mul, rat_add_div, Rat.mul_div_cancel hd_ne]
  have hbound : ∀ (m : Nat),
      ((m : Rat) - scaled) * ((d : Nat) : Rat) = ((m : Int) * (d : Int) - (m0 : Int) * (d : Int) - (rem : Int) : Int) := by
    intro m
    rw [hsc, rat_sub_mul, Rat.add_mul, Rat.div_mul_cancel hd_ne]
    rw [← Rat.intCast_natCast m, ← Rat.intCast_natCast m0, ← Rat.intCast_natCast rem, ← Rat.intCast_natCast d]
    simp only [← Rat.intCast_mul, ← Rat.intCast_add, ← Rat.intCast_sub]
    congr 1; omega
  have hle_half : ∀ (diff : Int), diff * 2 ≤ (d : Int) → -diff * 2 ≤ (d : Int) →
      rat_abs ((diff : Rat) / ((d : Nat) : Rat)) ≤ (1 / 2 : Rat) := by
    intro diff h2pos h2neg
    have h2d : (if 0 ≤ diff then diff else -diff) * 2 ≤ (d : Int) := by
      split
      · exact h2pos
      · exact h2neg
    have ha_eq : rat_abs ((diff : Rat) / ((d : Nat) : Rat)) =
        (((if 0 ≤ diff then diff else -diff) : Int) : Rat) / ((d : Nat) : Rat) := by
      unfold rat_abs
      by_cases hn : 0 ≤ diff
      · have hr : 0 ≤ (diff : Rat) / ((d : Nat) : Rat) :=
          Rat.mul_nonneg (Rat.intCast_nonneg.mpr hn) (Rat.le_of_lt (Rat.inv_pos.mpr hd_rat))
        rw [if_pos hn, if_pos hr]
      · have hlt : diff < 0 := by omega
        have hrn : ¬ (0 ≤ (diff : Rat) / ((d : Nat) : Rat)) := by
          apply Rat.not_le.mpr
          have hdl : (diff : Rat) < 0 := Rat.intCast_neg_iff.mpr hlt
          rw [Rat.div_def]
          exact (Rat.mul_neg_iff_of_pos_right (Rat.inv_pos.mpr hd_rat)).mpr hdl
        rw [if_neg hn, if_neg hrn, rat_zero_sub, ← rat_neg_div, Rat.intCast_neg]
    rw [ha_eq, rat_div_le_div_iff_mul_le hd_rat (by decide)]
    have h2c : (2 : Rat) = ((2 : Int) : Rat) := rfl
    have hdc : ((d : Nat) : Rat) = ((d : Int) : Rat) := rfl
    rw [Rat.one_mul, h2c, hdc, ← Rat.intCast_mul]
    exact Rat.intCast_le_intCast.mpr h2d
  unfold roundUnitRNE
  dsimp only
  split <;> rename_i hc1
  · -- 2 * rem > d -> m = m0 + 1
    have hdiff : ((m0 + 1 : Nat) : Rat) - scaled = (((d : Int) - (rem : Int) : Int) : Rat) / ((d : Nat) : Rat) := by
      have h1 := hbound (m0 + 1)
      have hm1 : (((m0 + 1 : Nat) : Rat) - scaled) * ((d : Nat) : Rat) = (((d : Int) - (rem : Int) : Int) : Rat) := by
        rw [h1]
        congr 1
        simp only [Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]
        omega
      calc ((m0 + 1 : Nat) : Rat) - scaled
          = (((m0 + 1 : Nat) : Rat) - scaled) * ((d : Nat) : Rat) / ((d : Nat) : Rat) := by
              rw [Rat.mul_div_cancel hd_ne]
        _ = _ := by rw [hm1]
    rw [hdiff]
    exact hle_half ((d : Int) - (rem : Int)) (by dsimp [n, d, rem] at hc1 hrem_lt ⊢; omega) (by dsimp [n, d, rem] at hc1 hrem_lt ⊢; omega)
  · split <;> rename_i hc2
    · -- 2 * rem < d -> m = m0
      have hdiff : ((m0 : Nat) : Rat) - scaled = ((-(rem : Int) : Int) : Rat) / ((d : Nat) : Rat) := by
        have h1 := hbound m0
        have hm0 : (((m0 : Nat) : Rat) - scaled) * ((d : Nat) : Rat) = ((-(rem : Int) : Int) : Rat) := by
          rw [h1]; simp
        calc ((m0 : Nat) : Rat) - scaled
            = (((m0 : Nat) : Rat) - scaled) * ((d : Nat) : Rat) / ((d : Nat) : Rat) := by
                rw [Rat.mul_div_cancel hd_ne]
          _ = _ := by rw [hm0]
      rw [hdiff]
      exact hle_half (-(rem : Int)) (by omega) (by dsimp [n, d, rem] at hc2 ⊢; omega)
    · split
      · -- 2 * rem = d, m = m0 + 1
        have hdiff : ((m0 + 1 : Nat) : Rat) - scaled = (((d : Int) - (rem : Int) : Int) : Rat) / ((d : Nat) : Rat) := by
          have h1 := hbound (m0 + 1)
          have hm1 : (((m0 + 1 : Nat) : Rat) - scaled) * ((d : Nat) : Rat) = (((d : Int) - (rem : Int) : Int) : Rat) := by
            rw [h1]; congr 1; simp only [Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]; omega
          calc ((m0 + 1 : Nat) : Rat) - scaled
              = (((m0 + 1 : Nat) : Rat) - scaled) * ((d : Nat) : Rat) / ((d : Nat) : Rat) := by
                  rw [Rat.mul_div_cancel hd_ne]
            _ = _ := by rw [hm1]
        rw [hdiff]
        exact hle_half ((d : Int) - (rem : Int)) (by dsimp [n, d, rem] at hc1 hc2 ⊢; omega) (by dsimp [n, d, rem] at hc1 hc2 ⊢; omega)
      · -- 2 * rem = d, m = m0
        have hdiff : ((m0 : Nat) : Rat) - scaled = ((-(rem : Int) : Int) : Rat) / ((d : Nat) : Rat) := by
          have h1 := hbound m0
          have hm0 : (((m0 : Nat) : Rat) - scaled) * ((d : Nat) : Rat) = ((-(rem : Int) : Int) : Rat) := by
            rw [h1]; simp
          calc ((m0 : Nat) : Rat) - scaled
              = (((m0 : Nat) : Rat) - scaled) * ((d : Nat) : Rat) / ((d : Nat) : Rat) := by
                  rw [Rat.mul_div_cancel hd_ne]
            _ = _ := by rw [hm0]
        rw [hdiff]
        exact hle_half (-(rem : Int)) (by omega) (by dsimp [n, d, rem] at hc1 hc2 ⊢; omega)

private def roundPosNormal64 (neg : Bool) (r : Rat) : BFloat64 :=
  let e := binadeExp r
  if e > 1023 then (if neg then negInf64 else posInf64)
  else if e < -1022 then
    -- Gradual underflow / subnormal rounding at quantum 2^(-1074)
    let m := roundUnitRNE (r / pow2Rat (-1074))
    if h : m < 2 ^ 52 then ⟨neg, 0, m, by decide, h⟩
    else ⟨neg, 1, 0, by decide, by decide⟩
  else
    let m := roundUnitRNE (r / pow2Rat (e - 52))
    if hm : m < 2 ^ 53 then
      let f := m - 2 ^ 52
      if he1 : 1 ≤ e + 1023 then
        if he2 : e + 1023 ≤ 2046 then
          ⟨neg, (e + 1023).toNat, f, by omega, by omega⟩
        else (if neg then negInf64 else posInf64)
      else (if neg then negInf64 else posInf64)
    else
      if he2 : e + 1024 ≤ 2046 then
        ⟨neg, (e + 1024).toNat, 0, by omega, by decide⟩
      else (if neg then negInf64 else posInf64)

/-- Constructive IEEE-754 Binary64 RNE rounding `Rat → BFloat64`. -/
def roundRatRNE64 (q : Rat) : BFloat64 :=
  if q == 0 then zero64 false
  else roundPosNormal64 (q < 0) (rat_abs q)

/-- Constructive normal-range precondition ("no underflow"): `q = 0 ∨ 2^(-1022) ≤ |q|`. -/
def NormalRange (q : Rat) : Prop :=
  q = 0 ∨ pow2Rat (-1022) ≤ rat_abs q

private theorem two_pow52_eq_pow2Rat : ((2 ^ 52 : Nat) : Rat) = pow2Rat 52 := by
  unfold pow2Rat; rw [if_pos (by omega)]; rfl

private theorem two_pow53_eq_pow2Rat : ((2 ^ 53 : Nat) : Rat) = pow2Rat 53 := by
  unfold pow2Rat; rw [if_pos (by omega)]; rfl

private theorem unit_roundoff_eq_pow2 : unit_roundoff = pow2Rat (-53) := by
  unfold unit_roundoff pow2Rat
  rw [if_neg (by omega)]
  have h53 : (-(-53 : Int)).toNat = 53 := by omega
  have hpow : (2 : Rat) ^ (53 : Nat) = ((2 ^ 53 : Nat) : Rat) := by
    have hp : ∀ k : Nat, (2 : Rat) ^ k = ((2 ^ k : Nat) : Rat) := by
      intro k
      induction k with
      | zero => rfl
      | succ n ih => rw [Rat.pow_succ, ih, Nat.pow_succ, Rat.natCast_mul]; rfl
    exact hp 53
  rw [h53, hpow]

private theorem half_eq_pow2 : (1 / 2 : Rat) = pow2Rat (-1) := by
  unfold pow2Rat
  rw [if_neg (by omega)]
  have h1 : (-(-1 : Int)).toNat = 1 := by omega
  rw [h1]
  rfl

private theorem toRat_normal (x : BFloat64) (h1 : x.exp ≠ 2047) (h2 : x.exp ≠ 0) :
    x.toRat = (if x.sign then -1 else 1) * ((2 ^ 52 + x.frac : Nat) : Rat) * pow2Rat ((x.exp : Int) - 1075) := by
  unfold BFloat64.toRat
  have b1 : (x.exp == 2047) = false := beq_false_of_ne h1
  have b2 : (x.exp == 0) = false := beq_false_of_ne h2
  rw [b1, b2]; rfl

private theorem roundPosNormal64_toRat_lt (neg : Bool) (r : Rat)
    (hov : ¬ (binadeExp r > 1023)) (huf : ¬ (binadeExp r < -1022))
    (hm : roundUnitRNE (r / pow2Rat (binadeExp r - 52)) < 2 ^ 53)
    (he1 : 1 ≤ binadeExp r + 1023) (he2 : binadeExp r + 1023 ≤ 2046)
    (hlo : 2 ^ 52 ≤ roundUnitRNE (r / pow2Rat (binadeExp r - 52))) :
    (roundPosNormal64 neg r).toRat =
      (if neg then -1 else 1) * ((roundUnitRNE (r / pow2Rat (binadeExp r - 52)) : Nat) : Rat) *
        pow2Rat (binadeExp r - 52) := by
  have hdef : roundPosNormal64 neg r =
      ⟨neg, (binadeExp r + 1023).toNat, roundUnitRNE (r / pow2Rat (binadeExp r - 52)) - 2 ^ 52,
        by omega, by omega⟩ := by
    unfold roundPosNormal64; dsimp only
    rw [if_neg hov, if_neg huf, dif_pos hm, dif_pos he1, dif_pos he2]
  rw [hdef, toRat_normal _ (by simp; omega) (by simp; omega)]
  have haddf : 2 ^ 52 + (roundUnitRNE (r / pow2Rat (binadeExp r - 52)) - 2 ^ 52) =
      roundUnitRNE (r / pow2Rat (binadeExp r - 52)) := Nat.add_sub_of_le hlo
  have hexpi : ((binadeExp r + 1023).toNat : Int) - 1075 = binadeExp r - 52 := by omega
  dsimp only
  rw [haddf, hexpi]

private theorem roundPosNormal64_ge_e2 (neg : Bool) (r : Rat)
    (hov : ¬ (binadeExp r > 1023)) (huf : ¬ (binadeExp r < -1022))
    (hm : ¬ (roundUnitRNE (r / pow2Rat (binadeExp r - 52)) < 2 ^ 53))
    (hfin : (roundPosNormal64 neg r).IsFiniteNormal) :
    binadeExp r + 1024 ≤ 2046 := by
  unfold roundPosNormal64 at hfin
  dsimp only at hfin
  rw [if_neg hov, if_neg huf, dif_neg hm] at hfin
  by_cases he2 : binadeExp r + 1024 ≤ 2046
  · exact he2
  · exfalso
    rw [dif_neg he2] at hfin
    cases neg <;> simp [posInf64, negInf64, BFloat64.IsFiniteNormal] at hfin

private theorem roundPosNormal64_toRat_ge (neg : Bool) (r : Rat)
    (hov : ¬ (binadeExp r > 1023)) (huf : ¬ (binadeExp r < -1022))
    (hm : ¬ (roundUnitRNE (r / pow2Rat (binadeExp r - 52)) < 2 ^ 53))
    (he2 : binadeExp r + 1024 ≤ 2046)
    (hm_eq : roundUnitRNE (r / pow2Rat (binadeExp r - 52)) = 2 ^ 53) :
    (roundPosNormal64 neg r).toRat =
      (if neg then -1 else 1) * ((roundUnitRNE (r / pow2Rat (binadeExp r - 52)) : Nat) : Rat) *
        pow2Rat (binadeExp r - 52) := by
  have hdef : roundPosNormal64 neg r = ⟨neg, (binadeExp r + 1024).toNat, 0, by omega, by decide⟩ := by
    unfold roundPosNormal64; dsimp only
    rw [if_neg hov, if_neg huf, dif_neg hm, dif_pos he2]
  rw [hdef, toRat_normal _ (by simp; omega) (by simp; omega)]
  dsimp only
  have hpow1 : pow2Rat (((binadeExp r + 1024).toNat : Int) - 1075) = pow2Rat (binadeExp r - 51) := by
    congr 1; omega
  have hexp_eq : (52 : Int) + (binadeExp r - 51) = 53 + (binadeExp r - 52) := by omega
  rw [Nat.add_zero, hpow1, hm_eq, two_pow52_eq_pow2Rat, two_pow53_eq_pow2Rat]
  rw [Rat.mul_assoc _ (pow2Rat 52) _, Rat.mul_assoc _ (pow2Rat 53) _, ← pow2Rat_add, ← pow2Rat_add, hexp_eq]

theorem roundRatRNE64_rel_bound (q : Rat)
    (h_nu : NormalRange q)
    (h_fin : (roundRatRNE64 q).IsFiniteNormal) :
    rat_abs ((roundRatRNE64 q).toRat - q) ≤ unit_roundoff * rat_abs q := by
  by_cases hq0 : q = 0
  · subst hq0
    simp [roundRatRNE64, zero64, BFloat64.toRat, rat_abs, Rat.sub_eq_add_neg, Rat.zero_add, Rat.neg_zero]
  · have hq0b : (q == 0) = false := beq_false_of_ne hq0
    have hrpos : 0 < rat_abs q := by
      unfold rat_abs
      split <;> rename_i hle
      · exact Rat.lt_of_le_of_ne hle (Ne.symm hq0)
      · have hlt := Rat.not_le.mp hle
        rw [rat_zero_sub]; exact rat_neg_pos.mpr hlt
    have he_nu : -1022 ≤ binadeExp (rat_abs q) := by
      rcases h_nu with hz | hlo
      · exact absurd hz hq0
      · have hhi := (binadeExp_bounds hrpos).2
        have hlt := rat_lt_of_le_of_lt hlo hhi
        by_cases hn : -1022 ≤ binadeExp (rat_abs q)
        · exact hn
        · exfalso
          have hle1 : binadeExp (rat_abs q) + 1 ≤ -1022 := by omega
          have hpow := pow2Rat_le_of_le hle1
          exact Rat.not_le.mpr hlt hpow
    have hnot_uf : ¬ (binadeExp (rat_abs q) < -1022) := by omega
    have hb := binadeExp_bounds hrpos
    let e := binadeExp (rat_abs q)
    have hpow_g : (0 : Rat) < pow2Rat (e - 52) := pow2Rat_pos _
    let scaled := rat_abs q / pow2Rat (e - 52)
    have hsc_lo : ((2 ^ 52 : Nat) : Rat) ≤ scaled := by
      rw [two_pow52_eq_pow2Rat, show (52 : Int) = e - (e - 52) by omega, ← pow2Rat_div_eq]
      exact (rat_div_le_div_iff_mul_le hpow_g hpow_g).mpr (Rat.mul_le_mul_of_nonneg_right hb.1 (Rat.le_of_lt hpow_g))
    have hsc_hi : scaled < ((2 ^ 53 : Nat) : Rat) := by
      rw [two_pow53_eq_pow2Rat, show (53 : Int) = (e + 1) - (e - 52) by omega, ← pow2Rat_div_eq]
      exact (rat_div_lt_div_iff_mul_lt hpow_g hpow_g).mpr (Rat.mul_lt_mul_of_pos_right hb.2 hpow_g)
    have hmb := roundUnitRNE_bounds hsc_lo hsc_hi
    have hsc_pos : 0 < scaled := rat_lt_of_lt_of_le (natCast_two_pow_pos 52) hsc_lo
    have hhalf := roundUnitRNE_half hsc_pos
    have hrr : roundRatRNE64 q = roundPosNormal64 (q < 0) (rat_abs q) := by
      unfold roundRatRNE64; rw [hq0b]; rfl
    rw [hrr] at h_fin ⊢
    by_cases he_ov : e > 1023
    · exfalso
      unfold roundPosNormal64 at h_fin
      dsimp only at h_fin
      rw [if_pos he_ov] at h_fin
      by_cases hqn : q < 0 <;> simp [hqn, posInf64, negInf64, BFloat64.IsFiniteNormal] at h_fin
    · have hexp_ok : 1 ≤ e + 1023 := by omega
      have hcore : ∀ (res : BFloat64),
          res.toRat = (if q < 0 then -1 else 1) * ((roundUnitRNE scaled : Nat) : Rat) * pow2Rat (e - 52) →
          rat_abs (res.toRat - q) ≤ unit_roundoff * rat_abs q := by
        intro res hval
        have hsign_q : q = (if q < 0 then -1 else 1) * rat_abs q := by
          by_cases hqn : q < 0
          · rw [if_pos hqn, rat_abs_eq_neg hqn, Rat.neg_mul, Rat.one_mul, Rat.neg_neg]
          · have hqnn : 0 ≤ q := Rat.not_lt.mp hqn
            rw [if_neg hqn, rat_abs_of_nonneg hqnn, Rat.one_mul]
        have hdiff : res.toRat - q = (if q < 0 then -1 else 1) *
            (((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat (e - 52) := by
          have hqs : rat_abs q = scaled * pow2Rat (e - 52) :=
            (Rat.div_mul_cancel (pow2Rat_ne_zero (e - 52))).symm
          by_cases hqn : q < 0
          · rw [if_pos hqn] at hval hsign_q ⊢
            have hq_eq : q = -1 * (scaled * pow2Rat (e - 52)) := by rw [hsign_q, hqs]
            rw [hval, hq_eq]
            simp [rat_sub_mul, rat_mul_sub]
            rw [Rat.mul_assoc (-1 : Rat) scaled (pow2Rat (e - 52))]
          · rw [if_neg hqn] at hval hsign_q ⊢
            have hq_eq : q = 1 * (scaled * pow2Rat (e - 52)) := by rw [hsign_q, hqs]
            rw [hval, hq_eq]
            simp [rat_sub_mul, rat_mul_sub]
        have habs_s : rat_abs (res.toRat - q) =
            rat_abs (((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat (e - 52) := by
          rw [hdiff]
          by_cases hqn : q < 0
          · rw [if_pos hqn, show (-1 : Rat) * (((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat (e - 52) =
                -((((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat (e - 52)) by
                  rw [Rat.neg_mul, Rat.one_mul, Rat.neg_mul], rat_abs_neg]
            unfold rat_abs
            by_cases hd : 0 ≤ (((roundUnitRNE scaled : Nat) : Rat) - scaled)
            · have hm : 0 ≤ (((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat (e - 52) :=
                Rat.mul_nonneg hd (Rat.le_of_lt hpow_g)
              rw [if_pos hd, if_pos hm]
            · have hm : ¬ (0 ≤ (((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat (e - 52)) := by
                intro hh
                have h1 := Rat.mul_nonneg hh (Rat.le_of_lt (Rat.inv_pos.mpr hpow_g))
                rw [Rat.mul_assoc, Rat.mul_inv_cancel _ (pow2Rat_ne_zero _), Rat.mul_one] at h1
                exact hd h1
              rw [if_neg hd, if_neg hm, rat_zero_sub, rat_zero_sub, Rat.neg_mul]
          · rw [if_neg hqn, Rat.one_mul]
            unfold rat_abs
            by_cases hd : 0 ≤ (((roundUnitRNE scaled : Nat) : Rat) - scaled)
            · have hm : 0 ≤ (((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat (e - 52) :=
                Rat.mul_nonneg hd (Rat.le_of_lt hpow_g)
              rw [if_pos hd, if_pos hm]
            · have hm : ¬ (0 ≤ (((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat (e - 52)) := by
                intro hh
                have h1 := Rat.mul_nonneg hh (Rat.le_of_lt (Rat.inv_pos.mpr hpow_g))
                rw [Rat.mul_assoc, Rat.mul_inv_cancel _ (pow2Rat_ne_zero _), Rat.mul_one] at h1
                exact hd h1
              rw [if_neg hd, if_neg hm, rat_zero_sub, rat_zero_sub, Rat.neg_mul]
        rw [habs_s]
        have hstep : rat_abs (((roundUnitRNE scaled : Nat) : Rat) - scaled) * pow2Rat (e - 52)
            ≤ (1 / 2 : Rat) * pow2Rat (e - 52) :=
          Rat.mul_le_mul_of_nonneg_right hhalf (Rat.le_of_lt hpow_g)
        have hhalf_pow : (1 / 2 : Rat) * pow2Rat (e - 52) = unit_roundoff * pow2Rat e := by
          rw [unit_roundoff_eq_pow2, half_eq_pow2, ← pow2Rat_add, ← pow2Rat_add]
          congr 1; omega
        have hu_nn : (0 : Rat) ≤ unit_roundoff := by
          rw [unit_roundoff_eq_pow2]
          exact pow2Rat_nonneg (-53)
        have hrhs : unit_roundoff * pow2Rat e ≤ unit_roundoff * rat_abs q :=
          Rat.mul_le_mul_of_nonneg_left hb.1 hu_nn
        exact Rat.le_trans hstep (by rw [hhalf_pow]; exact hrhs)
      apply hcore
      by_cases hm : roundUnitRNE scaled < 2 ^ 53
      · have he2 : e + 1023 ≤ 2046 := by omega
        have htr := roundPosNormal64_toRat_lt (decide (q < 0)) (rat_abs q) he_ov hnot_uf hm hexp_ok he2 hmb.1
        rw [htr]
        dsimp only [e, scaled]
        by_cases hqn : q < 0 <;> simp only [hqn, decide_true, decide_false, Bool.false_eq_true, ↓reduceIte]
      · have hm_eq : roundUnitRNE scaled = 2 ^ 53 := by omega
        have he2 := roundPosNormal64_ge_e2 (decide (q < 0)) (rat_abs q) he_ov hnot_uf hm h_fin
        have htr := roundPosNormal64_toRat_ge (decide (q < 0)) (rat_abs q) he_ov hnot_uf hm he2 hm_eq
        rw [htr]
        dsimp only [e, scaled]
        by_cases hqn : q < 0 <;> simp only [hqn, decide_true, decide_false, Bool.false_eq_true, ↓reduceIte]

-- ================================================================
-- §3. IEEE-754 operations & Higham §2.1 rounding theorems (0 axioms)
-- ================================================================

def BFloat64.add (a b : BFloat64) : BFloat64 :=
  if isNaN64 a || isNaN64 b then qNaN64
  else if isInf64 a && isInf64 b then
    if a.sign == b.sign then a else qNaN64
  else if isInf64 a then a
  else if isInf64 b then b
  else if isZero64 a && isZero64 b then zero64 (a.sign && b.sign)
  else roundRatRNE64 (a.toRat + b.toRat)

def BFloat64.mul (a b : BFloat64) : BFloat64 :=
  if isNaN64 a || isNaN64 b then qNaN64
  else if (isInf64 a && isZero64 b) || (isZero64 a && isInf64 b) then qNaN64
  else if isInf64 a || isInf64 b then
    if (a.sign != b.sign) then negInf64 else posInf64
  else if isZero64 a || isZero64 b then
    zero64 (a.sign != b.sign)
  else roundRatRNE64 (a.toRat * b.toRat)

def BFloat64.div (a b : BFloat64) : BFloat64 :=
  if isNaN64 a || isNaN64 b then qNaN64
  else if isInf64 a && isInf64 b then qNaN64
  else if isZero64 a && isZero64 b then qNaN64
  else if isZero64 b then if (a.sign != b.sign) then negInf64 else posInf64
  else if isInf64 a then if (a.sign != b.sign) then negInf64 else posInf64
  else if isInf64 b then zero64 (a.sign != b.sign)
  else roundRatRNE64 (a.toRat / b.toRat)

instance : Add BFloat64 where add := BFloat64.add
instance : Mul BFloat64 where mul := BFloat64.mul
instance : Div BFloat64 where div := BFloat64.div

private theorem two_sided_of_abs {d r : Rat} (h : rat_abs d ≤ r) :
    d ≤ r ∧ -d ≤ r := by
  unfold rat_abs at h
  by_cases hd : 0 ≤ d
  · rw [if_pos hd] at h
    have hneg : -d ≤ 0 := rat_neg_nonpos_of_nonneg hd
    exact ⟨h, Rat.le_trans hneg (Rat.le_trans hd h)⟩
  · have hlt : d < 0 := Rat.not_le.mp hd
    rw [if_neg hd, rat_zero_sub] at h
    have hpos : 0 ≤ -d := Rat.le_of_lt (rat_neg_pos.mpr hlt)
    exact ⟨Rat.le_trans (Rat.le_of_lt hlt) (Rat.le_trans hpos h), h⟩

/-- Higham 2002 §2.1 RNE bound for `BFloat64` multiplication (`0` axioms). -/
theorem BFloat64.mul_rne_bound {a b : BFloat64}
    (ha : a.IsFiniteNormal) (hb : b.IsFiniteNormal)
    (hab : (a * b).IsFiniteNormal)
    (hnu : NormalRange (a.toRat * b.toRat)) :
    (a * b).toRat - a.toRat * b.toRat ≤ unit_roundoff * rat_abs (a.toRat * b.toRat) ∧
    a.toRat * b.toRat - (a * b).toRat ≤ unit_roundoff * rat_abs (a.toRat * b.toRat) := by
  have hm : a * b = BFloat64.mul a b := rfl
  change (BFloat64.mul a b).IsFiniteNormal at hab
  unfold BFloat64.mul at hm hab
  rw [not_isNaN_of_finite ha, not_isNaN_of_finite hb,
      not_isInf_of_finite ha, not_isInf_of_finite hb] at hm hab
  by_cases hza : isZero64 a <;> by_cases hzb : isZero64 b
  · have ha0 : a.toRat = 0 := by
      rcases (by simpa [isZero64, Bool.and_eq_true, beq_iff_eq] using hza : a.exp = 0 ∧ a.frac = 0) with ⟨he0, hf0⟩
      simp [BFloat64.toRat, he0, hf0]
    have hb0 : b.toRat = 0 := by
      rcases (by simpa [isZero64, Bool.and_eq_true, beq_iff_eq] using hzb : b.exp = 0 ∧ b.frac = 0) with ⟨he0, hf0⟩
      simp [BFloat64.toRat, he0, hf0]
    simp [hm, hza, hzb, ha0, hb0, rat_abs, Rat.sub_eq_add_neg, Rat.zero_add, Rat.neg_zero]
  · have ha0 : a.toRat = 0 := by
      rcases (by simpa [isZero64, Bool.and_eq_true, beq_iff_eq] using hza : a.exp = 0 ∧ a.frac = 0) with ⟨he0, hf0⟩
      simp [BFloat64.toRat, he0, hf0]
    simp [hm, hza, hzb, ha0, rat_abs, Rat.sub_eq_add_neg, Rat.zero_add, Rat.neg_zero]
  · have hb0 : b.toRat = 0 := by
      rcases (by simpa [isZero64, Bool.and_eq_true, beq_iff_eq] using hzb : b.exp = 0 ∧ b.frac = 0) with ⟨he0, hf0⟩
      simp [BFloat64.toRat, he0, hf0]
    simp [hm, hza, hzb, hb0, rat_abs, Rat.sub_eq_add_neg, Rat.zero_add, Rat.neg_zero]
  · simp only [Bool.or_self, Bool.and_false, hza, hzb, Bool.false_eq_true, ↓reduceIte] at hm hab
    have hrel := roundRatRNE64_rel_bound (a.toRat * b.toRat) hnu hab
    rw [← hm] at hrel
    have h2 := two_sided_of_abs hrel
    refine ⟨h2.1, ?_⟩
    rw [← Rat.neg_sub ((a * b).toRat) (a.toRat * b.toRat)]
    exact h2.2

/-- Higham 2002 §2.1 RNE bound for `BFloat64` addition (`0` axioms). -/
theorem BFloat64.add_rne_bound {a b : BFloat64}
    (ha : a.IsFiniteNormal) (hb : b.IsFiniteNormal)
    (hab : (a + b).IsFiniteNormal)
    (hnu : NormalRange (a.toRat + b.toRat)) :
    (a + b).toRat - (a.toRat + b.toRat) ≤ unit_roundoff * rat_abs (a.toRat + b.toRat) ∧
    (a.toRat + b.toRat) - (a + b).toRat ≤ unit_roundoff * rat_abs (a.toRat + b.toRat) := by
  have hm : a + b = BFloat64.add a b := rfl
  change (BFloat64.add a b).IsFiniteNormal at hab
  unfold BFloat64.add at hm hab
  rw [not_isNaN_of_finite ha, not_isNaN_of_finite hb,
      not_isInf_of_finite ha, not_isInf_of_finite hb] at hm hab
  by_cases hzab : isZero64 a && isZero64 b
  · simp only [Bool.and_eq_true] at hzab
    have ha0 : a.toRat = 0 := by
      rcases (by simpa [isZero64, Bool.and_eq_true, beq_iff_eq] using hzab.1 : a.exp = 0 ∧ a.frac = 0) with ⟨he0, hf0⟩
      simp [BFloat64.toRat, he0, hf0]
    have hb0 : b.toRat = 0 := by
      rcases (by simpa [isZero64, Bool.and_eq_true, beq_iff_eq] using hzab.2 : b.exp = 0 ∧ b.frac = 0) with ⟨he0, hf0⟩
      simp [BFloat64.toRat, he0, hf0]
    simp [hm, hzab.1, hzab.2, ha0, hb0, rat_abs, Rat.sub_eq_add_neg, Rat.zero_add, Rat.neg_zero]
  · simp only [Bool.or_self, Bool.and_self, Bool.false_eq_true, ↓reduceIte, hzab] at hm hab
    have hrel := roundRatRNE64_rel_bound (a.toRat + b.toRat) hnu hab
    rw [← hm] at hrel
    have h2 := two_sided_of_abs hrel
    refine ⟨h2.1, ?_⟩
    rw [← Rat.neg_sub ((a + b).toRat) (a.toRat + b.toRat)]
    exact h2.2

/-- Higham 2002 §2.1 RNE bound for `BFloat64` division (`0` axioms). -/
theorem BFloat64.div_rne_bound {a b : BFloat64}
    (ha : a.IsFiniteNormal) (hb : b.IsFiniteNormal)
    (hab : (a / b).IsFiniteNormal)
    (hnu : NormalRange (a.toRat / b.toRat)) :
    (a / b).toRat - a.toRat / b.toRat ≤ unit_roundoff * rat_abs (a.toRat / b.toRat) ∧
    a.toRat / b.toRat - (a / b).toRat ≤ unit_roundoff * rat_abs (a.toRat / b.toRat) := by
  have hm : a / b = BFloat64.div a b := rfl
  change (BFloat64.div a b).IsFiniteNormal at hab
  unfold BFloat64.div at hm hab
  rw [not_isNaN_of_finite ha, not_isNaN_of_finite hb,
      not_isInf_of_finite ha, not_isInf_of_finite hb] at hm hab
  by_cases hzb : isZero64 b
  · by_cases hza : isZero64 a
    · simp only [Bool.or_self, Bool.and_self, Bool.false_eq_true, ↓reduceIte, hza, hzb] at hab
      simp [qNaN64, BFloat64.IsFiniteNormal] at hab
    · simp only [Bool.or_self, Bool.and_false, Bool.false_eq_true, ↓reduceIte, hza, hzb] at hab
      by_cases hsign : a.sign = b.sign <;> simp [hsign, posInf64, negInf64, BFloat64.IsFiniteNormal] at hab
  · simp only [Bool.or_self, Bool.and_false, Bool.false_eq_true, ↓reduceIte, hzb] at hm hab
    have hrel := roundRatRNE64_rel_bound (a.toRat / b.toRat) hnu hab
    rw [← hm] at hrel
    have h2 := two_sided_of_abs hrel
    refine ⟨h2.1, ?_⟩
    rw [← Rat.neg_sub ((a / b).toRat) (a.toRat / b.toRat)]
    exact h2.2

-- ================================================================
-- §4. Soundness Exorcism: Legacy Unconditional Float Axioms Refuted
-- ================================================================

/-- Exorcism 1: In IEEE-754 binary64, `(+∞) * 0.0 = qNaN`, refuting the unconditional
    axiom `a ≤ b → 0 ≤ c → 0 ≤ eps → a * c ≤ (b * c) + eps`. -/
theorem unsound_inf_mul_zero_counterexample :
    ∃ (a b c eps : BFloat64),
      a ≤ b ∧ zero64 false ≤ c ∧ zero64 false ≤ eps ∧ ¬ (a * c ≤ (b * c) + eps) := by
  refine ⟨one64, posInf64, zero64 false, zero64 false, ?_, ?_, ?_, ?_⟩
  · show BFloat64.le one64 posInf64
    simp [BFloat64.le, one64, posInf64, isNaN64, isInf64]
  · show BFloat64.le (zero64 false) (zero64 false)
    simp [BFloat64.le, zero64, isNaN64, isInf64]
  · show BFloat64.le (zero64 false) (zero64 false)
    simp [BFloat64.le, zero64, isNaN64, isInf64]
  · show ¬ BFloat64.le (BFloat64.mul one64 (zero64 false)) (BFloat64.add (BFloat64.mul posInf64 (zero64 false)) (zero64 false))
    simp [BFloat64.le, BFloat64.mul, BFloat64.add, one64, posInf64, zero64, qNaN64, isNaN64, isInf64, isZero64]

/-- Exorcism 2: In IEEE-754 binary64, `(-∞) + (+∞) = qNaN`, refuting the unconditional
    axiom `a ≤ b → 0 ≤ eps → a + c ≤ (b + c) + eps`. -/
theorem unsound_inf_add_neginf_counterexample :
    ∃ (a b c eps : BFloat64),
      a ≤ b ∧ zero64 false ≤ eps ∧ ¬ (a + c ≤ (b + c) + eps) := by
  refine ⟨negInf64, negInf64, posInf64, zero64 false, ?_, ?_, ?_⟩
  · show BFloat64.le negInf64 negInf64
    simp [BFloat64.le, negInf64, isNaN64, isInf64]
  · show BFloat64.le (zero64 false) (zero64 false)
    simp [BFloat64.le, zero64, isNaN64, isInf64]
  · show ¬ BFloat64.le (BFloat64.add negInf64 posInf64) (BFloat64.add (BFloat64.add negInf64 posInf64) (zero64 false))
    simp [BFloat64.le, BFloat64.add, negInf64, posInf64, zero64, qNaN64, isNaN64, isInf64]

end Sounio.IEEE754
