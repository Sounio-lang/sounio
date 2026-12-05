/-
  formal/lean4/det/Det/Binary32Correct.lean

  The composed correctness statement of the binary32 contract primitives.

  Earlier files prove the pieces: operands are read exactly (`decode_above`),
  the exact result is computed (`sumV_exact`, `prodV_exact`, `fma_operand_exact`),
  `roundFin` hands `finish` the value rounded to nearest-even (`roundFin_eq`), and
  overflow / FTZ decide on stated thresholds (`Det.Binary32Thresholds`). This file
  composes them into statements over raw bit patterns:

  * `add_correct`, `sub_correct`, `mul_correct`, `fma_correct`: for finite or zero
    operands, the result is either a zero (exact result 0) or
    `finish p (flushOf t M E) (rsig M) (rexp M E)` where `±M · 2^E` is the exact
    real result, read as an integer at a fixed scale;
  * `round_nearest_signed`: the rounded value is at least as close to the exact
    value as every finite binary32 value of either sign;
  * `after_outcome`: under `afterRounding`, the result is the signed zero exactly
    when the rounded value is below `2^-126`, the signed infinity when it is at
    least `2^128`, and otherwise decodes to that rounded value;
  * `add_after_rounding` (and its siblings): all of the above in one statement.

  Mathlib-free, no `sorry`, no custom axioms.
-/
import Det.Binary32Exact
import Det.Binary32Nearest
import Det.Binary32Thresholds

namespace Det.Binary32

/-! ## 1. The rounded value at a scale, and nearest of either sign -/

theorem ndist_self (a : Nat) : ndist a a = 0 := by simp [ndist]

theorem ndist_natAbs (a b : Nat) : ndist a b = ((a : Int) - (b : Int)).natAbs := by
  unfold ndist; split <;> omega

/-- `rexp` never drops more than 23 below the input exponent. -/
theorem rexp_ge (M : Nat) (E : Int) : E - 23 ≤ rexp M E := by
  simp only [rexp]
  split
  · omega
  · split <;> omega

theorem rval_small (M : Nat) (E S : Int) (hn : Nat.log2 M + 1 ≤ 24) (hS : S ≤ rexp M E) :
    rsig M * 2 ^ (rexp M E - S).toNat = M * 2 ^ (E - S).toNat := by
  simp only [rsig, rexp, if_pos hn] at hS ⊢
  generalize 24 - (Nat.log2 M + 1) = j at *
  rw [Nat.mul_assoc, ← Nat.pow_add]
  congr 2
  omega

theorem rval_large (M : Nat) (E S : Int) (hn : ¬ Nat.log2 M + 1 ≤ 24) (hS : S ≤ E) :
    rsig M * 2 ^ (rexp M E - S).toNat =
      rne M (Nat.log2 M + 1 - 24) * 2 ^ ((Nat.log2 M + 1 - 24) + (E - S).toNat) := by
  simp only [rsig, rexp, if_neg hn]
  generalize Nat.log2 M + 1 - 24 = k
  split
  · rename_i hc
    rw [hc, show (16777216 : Nat) = 8388608 * 2 from rfl, Nat.mul_assoc]
    congr 1
    rw [← Nat.pow_succ']
    congr 1
    omega
  · congr 2
    omega

/-- **Nearest, unified.** For every `M`, the value handed to `finish` is at least
    as close to `M · 2^E` as any magnitude `q' · 2^e'` with `q' < 2^24`, whether or
    not rounding was needed. -/
theorem round_nearest (M : Nat) (E S : Int) (hS : S + 23 ≤ E)
    (q' : Nat) (e' : Int) (hq' : q' < 2 ^ 24) (he' : S ≤ e') :
    ndist (M * 2 ^ (E - S).toNat) (rsig M * 2 ^ (rexp M E - S).toNat) ≤
      ndist (M * 2 ^ (E - S).toNat) (q' * 2 ^ (e' - S).toNat) := by
  by_cases hn : Nat.log2 M + 1 ≤ 24
  · have hS' : S ≤ rexp M E := by have := rexp_ge M E; omega
    rw [rval_small M E S hn hS', ndist_self]
    exact Nat.zero_le _
  · rw [rval_large M E S hn (by omega)]
    exact roundFin_nearest_binary32 M E S (by omega) (by omega) q' e' hq' he'

/-- **Nearest of either sign.** With signs restored, the rounded value
    `±rsig M · 2^rexp` is at least as close to the exact value `±M · 2^E` as every
    finite binary32 value `±q' · 2^e'`, whichever its sign. -/
theorem round_nearest_signed (p : Bool) (M : Nat) (E S : Int) (hS : S + 23 ≤ E)
    (s : Bool) (q' : Nat) (e' : Int) (hq' : q' < 2 ^ 24) (he' : S ≤ e') :
    (sgn p (M * 2 ^ (E - S).toNat) - sgn p (rsig M * 2 ^ (rexp M E - S).toNat)).natAbs ≤
      (sgn p (M * 2 ^ (E - S).toNat) - sgn s (q' * 2 ^ (e' - S).toNat)).natAbs := by
  have h1 := round_nearest M E S hS q' e' hq' he'
  have h0 := round_nearest M E S hS 0 S (Nat.two_pow_pos 24) (Int.le_refl S)
  simp only [ndist_natAbs] at h1 h0
  generalize M * 2 ^ (E - S).toNat = a at *
  generalize rsig M * 2 ^ (rexp M E - S).toNat = r at *
  generalize q' * 2 ^ (e' - S).toNat = c at *
  simp only [Nat.zero_mul] at h0
  cases p <;> cases s <;> simp only [sgn, Bool.false_eq_true, ↓reduceIte] <;> omega

/-! ## 2. Overflow / FTZ as a trichotomy under `afterRounding` -/

theorem decode_mkZero (neg : Bool) : decode (mkZero neg) = .zero neg := by
  cases neg <;> decide

theorem decode_mkInf (neg : Bool) : decode (mkInf neg) = .inf neg := by
  cases neg <;> decide

/-- **FTZ under `afterRounding`, both directions.** The result is the signed zero
    if and only if the value rounded to nearest-even is below `2^-126`. -/
theorem roundFin_after_zero_iff (neg : Bool) (M : Nat) (E S : Int) (hM : 0 < M)
    (hS1 : S ≤ rexp M E) (hS2 : S ≤ -126) :
    roundFin .afterRounding neg M E = mkZero neg ↔
      rsig M * 2 ^ (rexp M E - S).toNat < 2 ^ (-126 - S).toNat := by
  constructor
  · intro h
    apply Classical.byContradiction
    intro hnt
    obtain ⟨hq1, hq2⟩ := rsig_bounds M hM
    have hbe : ¬ rexp M E + 150 ≤ 0 := fun hle =>
      hnt ((below_min_normal_iff _ _ _ hq1 hq2 hS1 hS2).2 hle)
    by_cases hov : 255 ≤ rexp M E + 150
    · have hinf := roundFin_overflow .afterRounding neg M E S hM rfl hS1 (by omega)
        ((at_least_overflow_iff _ _ _ hq1 hq2 hS1 (by omega)).2 hov)
      have := congrArg decode (hinf.symm.trans h)
      rw [decode_mkInf, decode_mkZero] at this
      exact V.noConfusion this
    · have hn := roundFin_after_normal neg M E hM (by omega) (by omega)
      rw [h, decode_mkZero] at hn
      exact V.noConfusion hn
  · exact roundFin_after_ftz neg M E S hM hS1 hS2

/-- **Outcome under `afterRounding`.** Exactly one of: the rounded value is below
    `2^-126` and the result is the signed zero; it is at least `2^128` and the
    result is the signed infinity; or it lies in between and the result decodes
    to that rounded value. -/
theorem after_outcome (neg : Bool) (M : Nat) (E S : Int) (hM : 0 < M)
    (hS1 : S ≤ rexp M E) (hS2 : S ≤ -126) :
    (rsig M * 2 ^ (rexp M E - S).toNat < 2 ^ (-126 - S).toNat ∧
        finish neg false (rsig M) (rexp M E) = mkZero neg) ∨
    (2 ^ (128 - S).toNat ≤ rsig M * 2 ^ (rexp M E - S).toNat ∧
        finish neg false (rsig M) (rexp M E) = mkInf neg) ∨
    (2 ^ (-126 - S).toNat ≤ rsig M * 2 ^ (rexp M E - S).toNat ∧
        rsig M * 2 ^ (rexp M E - S).toNat < 2 ^ (128 - S).toNat ∧
        decode (finish neg false (rsig M) (rexp M E)) = .fin neg (rsig M) (rexp M E)) := by
  obtain ⟨hq1, hq2⟩ := rsig_bounds M hM
  have hfl : flushOf .afterRounding M E = false := rfl
  have hr : roundFin .afterRounding neg M E = finish neg false (rsig M) (rexp M E) := by
    rw [roundFin_eq, hfl]
  have tiny := below_min_normal_iff _ _ _ hq1 hq2 hS1 hS2
  have big := at_least_overflow_iff _ _ _ hq1 hq2 hS1 (by omega)
  by_cases h1 : rexp M E + 150 ≤ 0
  · left
    exact ⟨tiny.2 h1, by rw [← hr]; exact roundFin_after_ftz neg M E S hM hS1 hS2 (tiny.2 h1)⟩
  · by_cases h2 : 255 ≤ rexp M E + 150
    · right; left
      exact ⟨big.2 h2, by
        rw [← hr]; exact roundFin_overflow .afterRounding neg M E S hM rfl hS1 (by omega) (big.2 h2)⟩
    · right; right
      refine ⟨Nat.not_lt.1 (fun h => h1 (tiny.1 h)), Nat.not_le.1 (fun h => h2 (big.1 h)), ?_⟩
      rw [← hr]
      exact roundFin_after_normal neg M E hM (by omega) (by omega)

/-! ## 3. From an exact value to the rounded result -/

/-- What `roundV` does to an exact value read at a scale `E0`: a zero for an exact
    zero, otherwise `finish` applied to the RNE pair of the exact magnitude. -/
def RoundSpec (t : Tininess) (E0 : Int) (X : Int) (r : UInt32) : Prop :=
  (X = 0 ∧ ∃ s, r = mkZero s) ∨
  ∃ p M E, 0 < M ∧ E0 ≤ E ∧ sgn p (M * 2 ^ (E - E0).toNat) = X ∧
    r = finish p (flushOf t M E) (rsig M) (rexp M E)

theorem roundV_correct (t : Tininess) (v : V) (E0 : Int) (hv : V.Above E0 v) :
    RoundSpec t E0 ((v.valAt E0).getD 0) (roundV t v) := by
  cases v with
  | zero s => exact Or.inl ⟨rfl, s, rfl⟩
  | fin p m e =>
    by_cases hm : m = 0
    · left
      subst hm
      refine ⟨?_, p, ?_⟩
      · cases p <;> simp [V.valAt, sgn]
      · simp [roundV]
    · right
      refine ⟨p, m, e, Nat.pos_of_ne_zero hm, hv, ?_, ?_⟩
      · simp only [V.valAt, Option.getD]
        rw [sgn_mul, Int.natCast_pow]
        rfl
      · rw [roundV_fin t p m e hm, roundFin_eq]
  | inf _ => exact hv.elim
  | nan => exact hv.elim

/-! ## 4. The primitives over raw bit patterns -/

/-- A finite or zero binary32 pattern (not an infinity, not a NaN). -/
def IsFin (x : UInt32) : Prop := decode x ≠ .nan ∧ ∀ p, decode x ≠ .inf p

/-- The value of a finite pattern as an integer at scale `-150`: `val x = x · 2^150`. -/
def val (x : UInt32) : Int := ((decode x).valAt (-150)).getD 0

theorem above_mono {E E' : Int} (h : E' ≤ E) (v : V) (hv : V.Above E v) : V.Above E' v := by
  cases v with
  | zero _ => trivial
  | fin _ _ e => simp only [V.Above] at hv ⊢; omega
  | inf _ => exact hv.elim
  | nan => exact hv.elim

/-- Reading a value at a scale `d` lower multiplies it by `2^d`. -/
theorem valAt_shift (v : V) (E : Int) (d : Nat) (hv : V.Above E v) :
    (v.valAt (E - d)).getD 0 = (v.valAt E).getD 0 * 2 ^ d := by
  cases v with
  | zero _ => simp [V.valAt]
  | fin s m e =>
    simp only [V.Above] at hv
    simp only [V.valAt, Option.getD]
    rw [Int.mul_assoc, ← Int.pow_add]
    congr 2
    omega
  | inf _ => exact hv.elim
  | nan => exact hv.elim

theorem add_correct (t : Tininess) (a b : UInt32) (ha : IsFin a) (hb : IsFin b) :
    RoundSpec t (-150) (val a + val b) (add t a b) := by
  obtain ⟨hv, hab⟩ := sumV_exact _ _ (-150) (decode_above a ha.1 ha.2) (decode_above b hb.1 hb.2)
  have h := roundV_correct t _ (-150) hab
  rw [hv] at h
  exact h

theorem mul_correct (t : Tininess) (a b : UInt32) (ha : IsFin a) (hb : IsFin b) :
    RoundSpec t (-300) (val a * val b) (mul t a b) := by
  obtain ⟨hv, hab⟩ := prodV_exact _ _ (-150) (-150) (decode_above a ha.1 ha.2)
    (decode_above b hb.1 hb.2)
  have h := roundV_correct t _ (-150 + -150) hab
  rw [hv] at h
  exact h

/-- `fma` rounds `a · b + c` once. At scale `-300`, `c` reads as `val c · 2^150`. -/
theorem fma_correct (t : Tininess) (a b c : UInt32) (ha : IsFin a) (hb : IsFin b)
    (hc : IsFin c) :
    RoundSpec t (-300) (val a * val b + val c * 2 ^ 150) (fma t a b c) := by
  have hca := decode_above c hc.1 hc.2
  have hc3 : V.Above (-150 + -150) (decode c) := above_mono (by omega) _ hca
  obtain ⟨_, hp⟩ := prodV_exact _ _ (-150) (-150) (decode_above a ha.1 ha.2)
    (decode_above b hb.1 hb.2)
  obtain ⟨_, hs⟩ := sumV_exact _ _ (-150 + -150) hp hc3
  have hv := fma_operand_exact _ _ _ (-150) (-150) (decode_above a ha.1 ha.2)
    (decode_above b hb.1 hb.2) hc3
  have h := roundV_correct t _ (-150 + -150) hs
  rw [hv] at h
  have hsh := valAt_shift (decode c) (-150) 150 hca
  simp only [show (-150 : Int) - ((150 : Nat) : Int) = -150 + -150 from rfl] at hsh
  rw [hsh] at h
  exact h

/-! ### Negation and `sub` -/

def V.neg : V → V
  | .zero s => .zero (!s)
  | .fin s m e => .fin (!s) m e
  | .inf s => .inf (!s)
  | .nan => .nan

/-- Flipping bit 31 flips the sign of the decoded value and nothing else. -/
theorem decode_negBits (b : UInt32) : decode (negBits b) = (decode b).neg := by
  have hb : b.toNat < 4294967296 := b.toNat_lt
  have hx : (negBits b).toNat = b.toNat ^^^ 2 ^ 31 := by
    simp only [negBits, UInt32.toNat_xor]; rfl
  have hs : (negBits b).toNat / 2147483648 = b.toNat / 2147483648 ^^^ 1 := by
    rw [hx, show (2147483648 : Nat) = 2 ^ 31 from rfl, Nat.xor_div_two_pow,
      Nat.div_self (Nat.two_pow_pos 31)]
  have he : (negBits b).toNat / 8388608 % 256 = b.toNat / 8388608 % 256 := by
    rw [hx, show (8388608 : Nat) = 2 ^ 23 from rfl, Nat.xor_div_two_pow,
      show (256 : Nat) = 2 ^ 8 from rfl, Nat.xor_mod_two_pow,
      show (2 : Nat) ^ 31 / 2 ^ 23 % 2 ^ 8 = 0 from rfl, Nat.xor_zero]
  have hm : (negBits b).toNat % 8388608 = b.toNat % 8388608 := by
    rw [hx, show (8388608 : Nat) = 2 ^ 23 from rfl, Nat.xor_mod_two_pow,
      show (2 : Nat) ^ 31 % 2 ^ 23 = 0 from rfl, Nat.xor_zero]
  have hflip : ((b.toNat / 2147483648 ^^^ 1) == 1) = !(b.toNat / 2147483648 == 1) := by
    have : b.toNat / 2147483648 < 2 := by omega
    generalize b.toNat / 2147483648 = s at *
    match s, this with
    | 0, _ => rfl
    | 1, _ => rfl
  simp only [decode, unpack, hs, he, hm, hflip]
  by_cases h1 : (b.toNat / 8388608 % 256 == 255) = true <;>
    by_cases h2 : (b.toNat % 8388608 == 0) = true <;>
    by_cases h3 : (b.toNat / 8388608 % 256 == 0) = true <;>
    simp only [h1, h2, h3, if_true, if_false, Bool.false_eq_true, V.neg]

theorem valAt_neg (v : V) (E : Int) : ((v.neg).valAt E).getD 0 = -((v.valAt E).getD 0) := by
  cases v with
  | zero _ => simp [V.neg, V.valAt]
  | fin s m e => cases s <;> simp [V.neg, V.valAt, sgn, Int.neg_mul]
  | inf _ => rfl
  | nan => rfl

theorem isFin_negBits (b : UInt32) (hb : IsFin b) : IsFin (negBits b) := by
  rw [IsFin, decode_negBits]
  refine ⟨fun h => hb.1 ?_, fun p h => hb.2 (!p) ?_⟩
  · cases hd : decode b <;> rw [hd] at h <;> first | rfl | exact V.noConfusion h
  · cases hd : decode b <;> rw [hd] at h <;> simp_all [V.neg]

theorem sub_correct (t : Tininess) (a b : UInt32) (ha : IsFin a) (hb : IsFin b) :
    RoundSpec t (-150) (val a - val b) (sub t a b) := by
  have h := add_correct t a (negBits b) ha (isFin_negBits b hb)
  have hn : val (negBits b) = -val b := by
    simp only [val]; rw [decode_negBits]; exact valAt_neg _ _
  rw [hn, ← Int.sub_eq_add_neg] at h
  exact h

/-! ## 5. Everything at once, under the rule the silicon gate measures -/

/-- The outcome of a result under `afterRounding`, read at the scale `S = E0 - 23`:
    either an exact zero gives a zero; or the exact value is `±M · 2^E`, the
    rounded value `±rsig M · 2^rexp M E` is nearest among all finite binary32
    values of either sign at or above `S`, and the result is the signed zero, the
    signed infinity, or exactly that rounded value, by the thresholds. -/
def AfterOutcome (E0 X : Int) (r : UInt32) : Prop :=
  (X = 0 ∧ ∃ s, r = mkZero s) ∨
  ∃ p M E, 0 < M ∧ E0 ≤ E ∧ sgn p (M * 2 ^ (E - E0).toNat) = X ∧
    (∀ s q' e', q' < 2 ^ 24 → E0 - 23 ≤ e' →
      (sgn p (M * 2 ^ (E - (E0 - 23)).toNat) -
          sgn p (rsig M * 2 ^ (rexp M E - (E0 - 23)).toNat)).natAbs ≤
        (sgn p (M * 2 ^ (E - (E0 - 23)).toNat) -
          sgn s (q' * 2 ^ (e' - (E0 - 23)).toNat)).natAbs) ∧
    ((rsig M * 2 ^ (rexp M E - (E0 - 23)).toNat < 2 ^ (-126 - (E0 - 23)).toNat ∧
        r = mkZero p) ∨
     (2 ^ (128 - (E0 - 23)).toNat ≤ rsig M * 2 ^ (rexp M E - (E0 - 23)).toNat ∧
        r = mkInf p) ∨
     (2 ^ (-126 - (E0 - 23)).toNat ≤ rsig M * 2 ^ (rexp M E - (E0 - 23)).toNat ∧
        rsig M * 2 ^ (rexp M E - (E0 - 23)).toNat < 2 ^ (128 - (E0 - 23)).toNat ∧
        decode r = .fin p (rsig M) (rexp M E)))

theorem after_of_spec (E0 X : Int) (r : UInt32) (hE0 : E0 ≤ -103)
    (h : RoundSpec .afterRounding E0 X r) : AfterOutcome E0 X r := by
  rcases h with h | ⟨p, M, E, hM, hE, hX, hr⟩
  · exact Or.inl h
  · right
    have hfl : flushOf .afterRounding M E = false := rfl
    rw [hfl] at hr
    have hS1 : E0 - 23 ≤ rexp M E := by have := rexp_ge M E; omega
    refine ⟨p, M, E, hM, hE, hX, ?_, ?_⟩
    · intro s q' e' hq' he'
      exact round_nearest_signed p M E (E0 - 23) (by omega) s q' e' hq' he'
    · rw [hr]
      exact after_outcome p M E (E0 - 23) hM hS1 (by omega)

/-- **`add`, end to end (afterRounding).** For finite or zero operands, `add` is
    the signed zero of an exact zero, or the binary32 value nearest to the exact
    sum (of either sign, ties to even), flushed to zero below `2^-126` and
    overflowing to infinity at `2^128`. -/
theorem add_after_rounding (a b : UInt32) (ha : IsFin a) (hb : IsFin b) :
    AfterOutcome (-150) (val a + val b) (add .afterRounding a b) :=
  after_of_spec _ _ _ (by decide) (add_correct _ a b ha hb)

theorem sub_after_rounding (a b : UInt32) (ha : IsFin a) (hb : IsFin b) :
    AfterOutcome (-150) (val a - val b) (sub .afterRounding a b) :=
  after_of_spec _ _ _ (by decide) (sub_correct _ a b ha hb)

theorem mul_after_rounding (a b : UInt32) (ha : IsFin a) (hb : IsFin b) :
    AfterOutcome (-300) (val a * val b) (mul .afterRounding a b) :=
  after_of_spec _ _ _ (by decide) (mul_correct _ a b ha hb)

theorem fma_after_rounding (a b c : UInt32) (ha : IsFin a) (hb : IsFin b) (hc : IsFin c) :
    AfterOutcome (-300) (val a * val b + val c * 2 ^ 150) (fma .afterRounding a b c) :=
  after_of_spec _ _ _ (by decide) (fma_correct _ a b c ha hb hc)

-- Non-vacuity: 1.0 is a finite pattern, 1.0 − 2.0 = −1.0 at scale −150, and
-- flipping bit 31 of 1.0 reads −1.0.
example : IsFin 0x3F800000 := ⟨by decide, fun p => by cases p <;> decide⟩
example : val 0x3F800000 - val 0x40000000 = -(2 ^ 150) := by decide
example : decode (negBits 0x3F800000) = .fin true 8388608 (-23) := by decide

end Det.Binary32
