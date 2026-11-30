/-
  formal/lean4/det/Det/Binary32Thresholds.lean

  The overflow and flush-to-zero branches of `roundFin`, stated against values.

  `roundFin` always hands `finish` one normalized pair: the 24-bit significand
  `rsig M` and exponent `rexp M E` of the value rounded to nearest-even
  (`roundFin_eq`, `rsig_bounds`). With values compared exactly in Nat at a common
  scale `S` below every exponent involved:

  * overflow (`roundFin_overflow`): when the rounded value is at least `2^128`,
    the result is the infinity of the sign;
  * `Tininess.afterRounding` (`roundFin_after_ftz`): the result is the zero of
    the sign exactly when the rounded value is below `2^-126`, the smallest
    normal; otherwise (and below overflow) it is that rounded normal value;
  * `Tininess.beforeRounding` (`roundFin_before_ftz`): the result is the zero of
    the sign whenever the exact value is below `2^-126`.

  `afterRounding` is the rule the x86 silicon gate measures (0 mismatches on
  Intel and AMD); `beforeRounding` is its negative control.

  Mathlib-free, no `sorry`, no custom axioms.
-/
import Det.Binary32Round

namespace Det.Binary32

/-- Significand handed to `finish`: 24 bits, the value rounded to nearest-even. -/
def rsig (M : Nat) : Nat :=
  if Nat.log2 M + 1 ≤ 24 then M * 2 ^ (24 - (Nat.log2 M + 1))
  else if rne M (Nat.log2 M + 1 - 24) = 16777216 then 8388608
  else rne M (Nat.log2 M + 1 - 24)

/-- Exponent handed to `finish`. -/
def rexp (M : Nat) (E : Int) : Int :=
  if Nat.log2 M + 1 ≤ 24 then E - ((24 - (Nat.log2 M + 1) : Nat) : Int)
  else if rne M (Nat.log2 M + 1 - 24) = 16777216 then E + ((Nat.log2 M + 1 - 24 : Nat) : Int) + 1
  else E + ((Nat.log2 M + 1 - 24 : Nat) : Int)

/-- The flush decision, which depends only on the tininess rule and the exact value. -/
def flushOf (t : Tininess) (M : Nat) (E : Int) : Bool :=
  t == .beforeRounding && decide ((Nat.log2 M : Int) + E < -126)

theorem roundFin_eq (t : Tininess) (neg : Bool) (M : Nat) (E : Int) :
    roundFin t neg M E = finish neg (flushOf t M E) (rsig M) (rexp M E) := by
  simp only [roundFin, rsig, rexp, flushOf]
  split
  · rfl
  · split <;> rfl

theorem rsig_bounds (M : Nat) (hM : 0 < M) : 8388608 ≤ rsig M ∧ rsig M < 16777216 := by
  obtain ⟨hlo, hhi⟩ := log2_bounds M hM
  simp only [rsig]
  generalize hL : Nat.log2 M = L at *
  split
  · rename_i hn
    have hsplit : 2 ^ L * 2 ^ (24 - (L + 1)) = 8388608 := by
      rw [← Nat.pow_add, show L + (24 - (L + 1)) = 23 by omega]
    have hsplit2 : 2 ^ (L + 1) * 2 ^ (24 - (L + 1)) = 16777216 := by
      rw [← Nat.pow_add, show L + 1 + (24 - (L + 1)) = 24 by omega]
    exact ⟨by rw [← hsplit]; exact Nat.mul_le_mul_right _ hlo,
      by rw [← hsplit2]; exact Nat.mul_lt_mul_of_pos_right hhi (Nat.two_pow_pos _)⟩
  · rename_i hn
    have hge := rne_ge M (L + 1 - 24)
    have hle := rne_le M (L + 1 - 24)
    generalize hk : L + 1 - 24 = k at *
    have hP : 0 < 2 ^ k := Nat.two_pow_pos k
    have hd1 : 2 ^ 23 * 2 ^ k = 2 ^ L := by rw [← Nat.pow_add]; congr 1; omega
    have hd2 : 2 ^ 24 * 2 ^ k = 2 ^ (L + 1) := by rw [← Nat.pow_add]; congr 1; omega
    have hq0lo : 8388608 ≤ M / 2 ^ k :=
      (Nat.le_div_iff_mul_le hP).2 (by rw [show (8388608 : Nat) = 2 ^ 23 by rfl, hd1]; exact hlo)
    have hq0hi : M / 2 ^ k < 16777216 :=
      (Nat.div_lt_iff_lt_mul hP).2 (by rw [show (16777216 : Nat) = 2 ^ 24 by rfl, hd2]; exact hhi)
    split <;> omega

/-- For a 24-bit significand, the value is below the smallest normal `2^-126`
    exactly when the biased exponent is not positive. Read at a scale `S`. -/
theorem below_min_normal_iff (q : Nat) (e2 S : Int) (hq1 : 8388608 ≤ q) (hq2 : q < 16777216)
    (h1 : S ≤ e2) (h2 : S ≤ -126) :
    q * 2 ^ (e2 - S).toNat < 2 ^ (-126 - S).toNat ↔ e2 + 150 ≤ 0 := by
  generalize ha : (e2 - S).toNat = a
  generalize hb : (-126 - S).toNat = b
  constructor
  · intro h
    apply Classical.byContradiction
    intro hne
    have hab : b ≤ a + 23 := by omega
    have : 2 ^ b ≤ q * 2 ^ a := by
      calc 2 ^ b ≤ 2 ^ (23 + a) := Nat.pow_le_pow_right (by decide) (by omega)
        _ = 2 ^ 23 * 2 ^ a := Nat.pow_add 2 23 a
        _ ≤ q * 2 ^ a := Nat.mul_le_mul_right _ (by rw [show (2 : Nat) ^ 23 = 8388608 from rfl]; exact hq1)
    omega
  · intro h
    calc q * 2 ^ a < 2 ^ 24 * 2 ^ a :=
          Nat.mul_lt_mul_of_pos_right (by rw [show (2 : Nat) ^ 24 = 16777216 from rfl]; exact hq2)
            (Nat.two_pow_pos a)
      _ = 2 ^ (24 + a) := (Nat.pow_add 2 24 a).symm
      _ ≤ 2 ^ b := Nat.pow_le_pow_right (by decide) (by omega)

/-- For a 24-bit significand, the value is at least `2^128` (beyond the largest
    finite binary32) exactly when the biased exponent reaches 255. -/
theorem at_least_overflow_iff (q : Nat) (e2 S : Int) (hq1 : 8388608 ≤ q) (hq2 : q < 16777216)
    (h1 : S ≤ e2) (h2 : S ≤ 128) :
    2 ^ (128 - S).toNat ≤ q * 2 ^ (e2 - S).toNat ↔ 255 ≤ e2 + 150 := by
  generalize ha : (e2 - S).toNat = a
  generalize hb : (128 - S).toNat = b
  constructor
  · intro h
    apply Classical.byContradiction
    intro hne
    have : q * 2 ^ a < 2 ^ b := by
      calc q * 2 ^ a < 2 ^ 24 * 2 ^ a :=
            Nat.mul_lt_mul_of_pos_right (by rw [show (2 : Nat) ^ 24 = 16777216 from rfl]; exact hq2)
              (Nat.two_pow_pos a)
        _ = 2 ^ (24 + a) := (Nat.pow_add 2 24 a).symm
        _ ≤ 2 ^ b := Nat.pow_le_pow_right (by decide) (by omega)
    omega
  · intro h
    calc 2 ^ b ≤ 2 ^ (23 + a) := Nat.pow_le_pow_right (by decide) (by omega)
      _ = 2 ^ 23 * 2 ^ a := Nat.pow_add 2 23 a
      _ ≤ q * 2 ^ a := Nat.mul_le_mul_right _ (by rw [show (2 : Nat) ^ 23 = 8388608 from rfl]; exact hq1)

/-- **Overflow.** If the value rounded to nearest-even is at least `2^128` and the
    result is not flushed, `roundFin` returns the infinity of the sign. -/
theorem roundFin_overflow (t : Tininess) (neg : Bool) (M : Nat) (E S : Int) (hM : 0 < M)
    (hfl : flushOf t M E = false) (hS1 : S ≤ rexp M E) (hS2 : S ≤ 128)
    (hbig : 2 ^ (128 - S).toNat ≤ rsig M * 2 ^ (rexp M E - S).toNat) :
    roundFin t neg M E = mkInf neg := by
  obtain ⟨hq1, hq2⟩ := rsig_bounds M hM
  have he := (at_least_overflow_iff _ _ _ hq1 hq2 hS1 hS2).1 hbig
  rw [roundFin_eq, hfl]
  simp only [finish, Bool.false_eq_true, if_false]
  rw [if_pos (by omega)]

/-- **FTZ under `afterRounding`.** The result is the zero of the sign exactly when
    the value rounded to nearest-even is below the smallest normal `2^-126`. -/
theorem roundFin_after_ftz (neg : Bool) (M : Nat) (E S : Int) (hM : 0 < M)
    (hS1 : S ≤ rexp M E) (hS2 : S ≤ -126)
    (htiny : rsig M * 2 ^ (rexp M E - S).toNat < 2 ^ (-126 - S).toNat) :
    roundFin .afterRounding neg M E = mkZero neg := by
  obtain ⟨hq1, hq2⟩ := rsig_bounds M hM
  have he := (below_min_normal_iff _ _ _ hq1 hq2 hS1 hS2).1 htiny
  rw [roundFin_eq]
  have hfl : flushOf .afterRounding M E = false := rfl
  rw [hfl]
  simp only [finish, Bool.false_eq_true, if_false]
  rw [if_neg (by omega), if_pos he]

/-- Under `afterRounding`, a rounded value at or above `2^-126` and below `2^128`
    is returned as that normal value: no flush. -/
theorem roundFin_after_normal (neg : Bool) (M : Nat) (E : Int) (hM : 0 < M)
    (he1 : 1 ≤ rexp M E + 150) (he2 : rexp M E + 150 ≤ 254) :
    decode (roundFin .afterRounding neg M E) = .fin neg (rsig M) (rexp M E) := by
  obtain ⟨hq1, hq2⟩ := rsig_bounds M hM
  rw [roundFin_eq]
  exact finish_normal neg _ _ hq1 hq2 he1 he2

/-- The exact value `M · 2^E` is below `2^-126` exactly when `log2 M + E < -126`;
    this is the test `beforeRounding` applies. Read at a scale `S`. -/
theorem exact_tiny_iff (M : Nat) (E S : Int) (hM : 0 < M) (h1 : S ≤ E) (h2 : S ≤ -126) :
    M * 2 ^ (E - S).toNat < 2 ^ (-126 - S).toNat ↔ (Nat.log2 M : Int) + E < -126 := by
  obtain ⟨hlo, hhi⟩ := log2_bounds M hM
  generalize hL : Nat.log2 M = L at *
  generalize ha : (E - S).toNat = a
  generalize hb : (-126 - S).toNat = b
  constructor
  · intro h
    apply Classical.byContradiction
    intro hne
    have : 2 ^ b ≤ M * 2 ^ a := by
      calc 2 ^ b ≤ 2 ^ (L + a) := Nat.pow_le_pow_right (by decide) (by omega)
        _ = 2 ^ L * 2 ^ a := Nat.pow_add 2 L a
        _ ≤ M * 2 ^ a := Nat.mul_le_mul_right _ hlo
    omega
  · intro h
    calc M * 2 ^ a < 2 ^ (L + 1) * 2 ^ a := Nat.mul_lt_mul_of_pos_right hhi (Nat.two_pow_pos a)
      _ = 2 ^ (L + 1 + a) := (Nat.pow_add 2 (L + 1) a).symm
      _ ≤ 2 ^ b := Nat.pow_le_pow_right (by decide) (by omega)

/-- **FTZ under `beforeRounding`.** The result is the zero of the sign whenever the
    exact value is below `2^-126`, whatever it would round to. -/
theorem roundFin_before_ftz (neg : Bool) (M : Nat) (E S : Int) (hM : 0 < M)
    (h1 : S ≤ E) (h2 : S ≤ -126)
    (htiny : M * 2 ^ (E - S).toNat < 2 ^ (-126 - S).toNat) :
    roundFin .beforeRounding neg M E = mkZero neg := by
  have h := (exact_tiny_iff M E S hM h1 h2).1 htiny
  rw [roundFin_eq]
  have hfl : flushOf .beforeRounding M E = true := by simp [flushOf, h]
  rw [hfl]
  rfl

-- The tininess boundary, kernel-checked: (2^25 - 1) · 2^-151 lies just below 2^-126 and
-- rounds (a tie, to even) up to 2^-126. afterRounding returns the smallest normal
-- 0x00800000; beforeRounding flushes it to +0. This is the class the silicon gate
-- uses as its negative control.
example : roundFin .afterRounding false 33554431 (-151) = 0x00800000 := by decide
example : roundFin .beforeRounding false 33554431 (-151) = 0x00000000 := by decide
example : decode (roundFin .afterRounding false 33554431 (-151)) =
    .fin false (rsig 33554431) (rexp 33554431 (-151)) :=
  roundFin_after_normal false 33554431 (-151) (by decide) (by decide) (by decide)
example : roundFin .beforeRounding false 33554431 (-151) = mkZero false :=
  roundFin_before_ftz false 33554431 (-151) (-151) (by decide) (by decide) (by decide) (by decide)
-- Overflow: (2^24 - 1) · 2^104 is the largest finite value; one more ulp of input,
-- 2^24 · 2^104 = 2^128, overflows.
example : roundFin .afterRounding false 16777215 104 = 0x7F7FFFFF := by decide
example : roundFin .afterRounding false 33554431 104 = mkInf false :=
  roundFin_overflow .afterRounding false 33554431 104 0 (by decide) (by decide) (by decide)
    (by decide) (by decide)

end Det.Binary32
