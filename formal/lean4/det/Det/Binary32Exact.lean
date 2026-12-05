/-
  formal/lean4/det/Det/Binary32Exact.lean

  The exact layer of `Det.Binary32` computes what it claims: `sumV` is the sum
  and `prodV` the product of the represented values, with no rounding.

  Values are read as scaled integers, not rationals. A finite or zero `V` read
  at a scale `E` is the integer `v / 2^E` (`V.valAt`); `V.Above E v` says that
  this reading is exact (every finite exponent is at least `E`). The theorems
  state, for operands above the scale:

    valAt (sumV x y) E          = valAt x E + valAt y E
    valAt (prodV x y) (Ex + Ey) = valAt x Ex * valAt y Ey

  and hence the value `fma` hands to its single rounding is exactly `a * b + c`.

  Mathlib-free, no `sorry`, no custom axioms.
-/
import Det.Binary32

namespace Det.Binary32

/-- The value at scale `E`, i.e. `v / 2^E`, for a finite exponent `e ≥ E`;
    `none` for infinities and NaN. A zero is 0 at every scale. -/
def V.valAt : V → Int → Option Int
  | .zero _, _ => some 0
  | .fin s m e, E => some (sgn s m * (2 : Int) ^ (e - E).toNat)
  | .inf _, _ => none
  | .nan, _ => none

/-- Every finite exponent of `v` is at least `E` (so `valAt v E` is exact), and `v`
    is not an infinity or NaN. -/
def V.Above (E : Int) : V → Prop
  | .zero _ => True
  | .fin _ _ e => E ≤ e
  | .inf _ => False
  | .nan => False

theorem sgn_mul (s : Bool) (m n : Nat) : sgn s (m * n) = sgn s m * (n : Int) := by
  cases s <;> simp [sgn, Int.natCast_mul, Int.neg_mul]

theorem sgn_zero (s : Bool) : sgn s 0 = 0 := by cases s <;> rfl

theorem sgn_mul_sgn (p q : Bool) (a b : Nat) :
    sgn (p != q) (a * b) = sgn p a * sgn q b := by
  cases p <;> cases q <;> simp [sgn, Int.natCast_mul, Int.neg_mul, Int.mul_neg, Int.neg_neg]

/-- The sign-magnitude split of an integer recovers it. -/
theorem sgn_natAbs (t : Int) : sgn (decide (t < 0)) t.natAbs = t := by
  by_cases h : t < 0
  · simp only [sgn, h, decide_true, if_true]; omega
  · simp only [sgn, h, decide_false, Bool.false_eq_true, if_false]; omega

theorem pow_toNat_add (a b c : Int) (h1 : b ≤ a) (h2 : c ≤ b) :
    (2 : Int) ^ (a - b).toNat * (2 : Int) ^ (b - c).toNat = (2 : Int) ^ (a - c).toNat := by
  rw [← Int.pow_add]
  congr 1
  omega

/-- `norm` does not change the value. -/
theorem norm_valAt (v : V) (E : Int) : v.norm.valAt E = v.valAt E := by
  cases v with
  | fin s m e =>
    cases m with
    | zero => simp [V.norm, V.valAt, sgn_zero]
    | succ k => rfl
  | _ => rfl

/-- `norm` does not change the scale condition. -/
theorem norm_above (v : V) (E : Int) (h : V.Above E v) : V.Above E v.norm := by
  cases v with
  | fin s m e =>
    cases m with
    | zero => trivial
    | succ k => exact h
  | _ => exact h

/-- Exactness of the case-split sum at any scale below both operands. -/
theorem sumV0_exact (x y : V) (E : Int) (hx : V.Above E x) (hy : V.Above E y) :
    (sumV0 x y).valAt E = some (((x.valAt E).getD 0) + ((y.valAt E).getD 0)) ∧
    V.Above E (sumV0 x y) := by
  cases x with
  | nan => exact False.elim hx
  | inf _ => exact False.elim hx
  | zero p =>
    cases y with
    | nan => exact False.elim hy
    | inf _ => exact False.elim hy
    | zero q => exact ⟨by simp [sumV0, V.valAt], trivial⟩
    | fin s m e => exact ⟨by simp [sumV0, V.valAt], hy⟩
  | fin s1 m1 e1 =>
    cases y with
    | nan => exact False.elim hy
    | inf _ => exact False.elim hy
    | zero q => exact ⟨by simp [sumV0, V.valAt], hx⟩
    | fin s2 m2 e2 =>
      have hx0 : E ≤ e1 := hx
      have hy0 : E ≤ e2 := hy
      have he1 : min e1 e2 ≤ e1 := Int.min_le_left e1 e2
      have he2 : min e1 e2 ≤ e2 := Int.min_le_right e1 e2
      have hE : E ≤ min e1 e2 := Int.le_min.2 ⟨hx0, hy0⟩
      have hx' : sgn s1 m1 * (2 : Int) ^ (e1 - E).toNat =
          sgn s1 (m1 * 2 ^ (e1 - min e1 e2).toNat) * (2 : Int) ^ (min e1 e2 - E).toNat := by
        rw [sgn_mul, Int.mul_assoc, Int.natCast_pow, show ((2 : Nat) : Int) = 2 from rfl,
          pow_toNat_add e1 (min e1 e2) E he1 hE]
      have hy' : sgn s2 m2 * (2 : Int) ^ (e2 - E).toNat =
          sgn s2 (m2 * 2 ^ (e2 - min e1 e2).toNat) * (2 : Int) ^ (min e1 e2 - E).toNat := by
        rw [sgn_mul, Int.mul_assoc, Int.natCast_pow, show ((2 : Nat) : Int) = 2 from rfl,
          pow_toNat_add e2 (min e1 e2) E he2 hE]
      simp only [sumV0, V.valAt, Option.getD]
      rw [hx', hy', ← Int.add_mul]
      generalize sgn s1 (m1 * 2 ^ (e1 - min e1 e2).toNat) +
          sgn s2 (m2 * 2 ^ (e2 - min e1 e2).toNat) = t
      by_cases h0 : t = 0
      · subst h0; simp [V.Above]
      · simp [h0, V.Above, sgn_natAbs, hE]

/-- Exactness of the case-split product: the scales add. -/
theorem prodV0_exact (x y : V) (Ex Ey : Int) (hx : V.Above Ex x) (hy : V.Above Ey y) :
    (prodV0 x y).valAt (Ex + Ey) = some (((x.valAt Ex).getD 0) * ((y.valAt Ey).getD 0)) ∧
    V.Above (Ex + Ey) (prodV0 x y) := by
  cases x with
  | nan => exact False.elim hx
  | inf _ => exact False.elim hx
  | zero p =>
    cases y with
    | nan => exact False.elim hy
    | inf _ => exact False.elim hy
    | zero q => exact ⟨by simp [prodV0, V.valAt], trivial⟩
    | fin s m e => exact ⟨by simp [prodV0, V.valAt], trivial⟩
  | fin p m1 e1 =>
    cases y with
    | nan => exact False.elim hy
    | inf _ => exact False.elim hy
    | zero q => exact ⟨by simp [prodV0, V.valAt], trivial⟩
    | fin q m2 e2 =>
      have hx0 : Ex ≤ e1 := hx
      have hy0 : Ey ≤ e2 := hy
      refine ⟨?_, show Ex + Ey ≤ e1 + e2 by omega⟩
      simp only [prodV0, V.valAt, Option.getD]
      congr 1
      rw [sgn_mul_sgn]
      have hsplit : (2 : Int) ^ (e1 + e2 - (Ex + Ey)).toNat =
          (2 : Int) ^ (e1 - Ex).toNat * (2 : Int) ^ (e2 - Ey).toNat := by
        rw [← Int.pow_add]; congr 1; omega
      rw [hsplit, Int.mul_assoc, Int.mul_assoc, Int.mul_left_comm (sgn q m2)]

/-- **`sumV` is the exact sum.** For operands that are finite or zero and lie
    above the scale `E`, the result lies above `E` and its value at `E` is the sum. -/
theorem sumV_exact (x y : V) (E : Int) (hx : V.Above E x) (hy : V.Above E y) :
    (sumV x y).valAt E = some (((x.valAt E).getD 0) + ((y.valAt E).getD 0)) ∧
    V.Above E (sumV x y) := by
  simp only [sumV]
  rw [← norm_valAt x E, ← norm_valAt y E]
  exact sumV0_exact _ _ E (norm_above x E hx) (norm_above y E hy)

/-- **`prodV` is the exact product**; scales add. -/
theorem prodV_exact (x y : V) (Ex Ey : Int) (hx : V.Above Ex x) (hy : V.Above Ey y) :
    (prodV x y).valAt (Ex + Ey) = some (((x.valAt Ex).getD 0) * ((y.valAt Ey).getD 0)) ∧
    V.Above (Ex + Ey) (prodV x y) := by
  simp only [prodV]
  rw [← norm_valAt x Ex, ← norm_valAt y Ey]
  exact prodV0_exact _ _ Ex Ey (norm_above x Ex hx) (norm_above y Ey hy)

/-- **The value `fma` rounds is exactly `a * b + c`.** Read at the scale of the
    product, the exact value handed to `roundV` is the product of the operand
    values plus the addend's value, for finite or zero operands above the scales. -/
theorem fma_operand_exact (a b c : V) (Ea Eb : Int)
    (ha : V.Above Ea a) (hb : V.Above Eb b) (hc : V.Above (Ea + Eb) c) :
    (sumV (prodV a b) c).valAt (Ea + Eb) =
      some (((a.valAt Ea).getD 0) * ((b.valAt Eb).getD 0) + ((c.valAt (Ea + Eb)).getD 0)) := by
  obtain ⟨hp, hpa⟩ := prodV_exact a b Ea Eb ha hb
  rw [(sumV_exact _ _ _ hpa hc).1, hp]
  rfl

/-- Every decoded finite or zero pattern lies above `-150`, so every binary32
    operand of `add`, `sub` and the addend of `fma` is read exactly at that
    scale, and every product of two decoded operands at `-300`. -/
theorem decode_above (x : UInt32) (h : decode x ≠ .nan) (hi : ∀ p, decode x ≠ .inf p) :
    V.Above (-150) (decode x) := by
  unfold decode at h hi ⊢
  by_cases h1 : ((unpack x).e == 255) = true
  · by_cases h2 : ((unpack x).m == 0) = true
    · simp only [h1, h2, if_true] at hi; exact absurd rfl (hi _)
    · simp only [h1, h2, if_true, Bool.false_eq_true, if_false] at h; exact absurd rfl h
  · by_cases h3 : ((unpack x).e == 0) = true
    · simp only [h1, h3, Bool.false_eq_true, if_false, if_true, V.Above]
    · simp only [h1, h3, Bool.false_eq_true, if_false, V.Above]; omega

-- Concrete readings (kernel-checked by `decide`):
-- 1.0 + 2.0 = 3.0 at the operand scale -150, and 1.5 * -2.5 = -3.75 at -300.
example : (sumV (decode 0x3F800000) (decode 0x40000000)).valAt (-150) = some (3 * 2 ^ 150) := by
  decide
set_option exponentiation.threshold 512 in
example : (prodV (decode 0x3FC00000) (decode 0xC0200000)).valAt (-300) =
    some (-(15 * 2 ^ 298)) := by
  decide

end Det.Binary32
