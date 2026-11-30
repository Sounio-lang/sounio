/-
  formal/lean4/det/Det/Binary32Round.lean

  `roundFin` (the finite case of `roundV`) rounds to nearest, ties to even, at
  24 significant bits.

  For an exact value `±M · 2^E` with `M > 0`, let `n = log2 M + 1` be its bit
  length. Away from overflow and flush-to-zero:

  * `n ≤ 24` (`roundFin_small`): the value is representable; the result decodes
    to `±(M · 2^(24-n)) · 2^(E-(24-n))`, the same value, with a 24-bit significand.
  * `n > 24` (`roundFin_large`): with `k = n - 24`, the result decodes to a
    24-bit significand `q` and exponent `e2 ≥ E + k` with
    `q · 2^(e2 - (E+k)) = rne M k`; a carry to `2^24` renormalizes to
    `2^23 · 2^(E+k+1)`. By `rne_spec`, `rne_tie_even` and `rne_nearest`,
    `rne M k · 2^k` is the multiple of `2^k` nearest to `M`, with `rne M k` even on
    a tie: the result is the point of the grid of spacing `2^(E+k)` nearest to
    `M · 2^E`, ties to even. (A carry can move it into the next binade; nearest
    among all binary32 values across binades is not stated here.)

  Mathlib-free, no `sorry`, no custom axioms.
-/
import Det.Binary32

namespace Det.Binary32

/-- A normal `finish` decodes to exactly the significand and exponent it was given. -/
theorem finish_normal (neg : Bool) (q : Nat) (e2 : Int)
    (hq1 : 8388608 ≤ q) (hq2 : q < 16777216) (he1 : 1 ≤ e2 + 150) (he2 : e2 + 150 ≤ 254) :
    decode (finish neg false q e2) = .fin neg q e2 := by
  have hnot1 : ¬ (e2 + 150 ≥ 255) := by omega
  have hnot2 : ¬ (e2 + 150 ≤ 0) := by omega
  simp only [finish, hnot1, hnot2, if_false, Bool.false_eq_true]
  have hs : signBit neg < 2 := by cases neg <;> decide
  have hu := unpack_pack ⟨signBit neg, (e2 + 150).toNat, q - 8388608⟩ hs (by show (e2 + 150).toNat < 256; omega) (by show q - 8388608 < 8388608; omega)
  unfold decode
  rw [hu]
  have h255 : ((e2 + 150).toNat == 255) = false := by simp; omega
  have h0 : ((e2 + 150).toNat == 0) = false := by simp; omega
  have hsb : (signBit neg == 1) = neg := by cases neg <;> rfl
  simp only [h255, h0, Bool.false_eq_true, if_false, hsb]
  congr 1
  · omega
  · omega

/-- Bit-length bounds: `2^(n-1) ≤ M < 2^n` for `n = log2 M + 1`. -/
theorem log2_bounds (M : Nat) (hM : 0 < M) :
    2 ^ Nat.log2 M ≤ M ∧ M < 2 ^ (Nat.log2 M + 1) :=
  ⟨Nat.log2_self_le (by omega), Nat.lt_log2_self⟩

theorem rne_ge (M k : Nat) : M / 2 ^ k ≤ rne M k := by
  simp only [rne]; split <;> (try split) <;> (try split) <;> omega

theorem rne_le (M k : Nat) : rne M k ≤ M / 2 ^ k + 1 := by
  simp only [rne]; split <;> (try split) <;> (try split) <;> omega

/-- Representable case: at most 24 bits, the significand is shifted up exactly. -/
theorem roundFin_small (t : Tininess) (neg : Bool) (M : Nat) (E : Int) (hM : 0 < M)
    (hn : Nat.log2 M + 1 ≤ 24)
    (hfl : (t == .beforeRounding && decide ((Nat.log2 M : Int) + E < -126)) = false)
    (he1 : 1 ≤ E - ((24 - (Nat.log2 M + 1) : Nat) : Int) + 150)
    (he2 : E - ((24 - (Nat.log2 M + 1) : Nat) : Int) + 150 ≤ 254) :
    decode (roundFin t neg M E) =
      .fin neg (M * 2 ^ (24 - (Nat.log2 M + 1))) (E - ((24 - (Nat.log2 M + 1) : Nat) : Int)) ∧
    8388608 ≤ M * 2 ^ (24 - (Nat.log2 M + 1)) ∧ M * 2 ^ (24 - (Nat.log2 M + 1)) < 16777216 := by
  obtain ⟨hlo, hhi⟩ := log2_bounds M hM
  generalize hL : Nat.log2 M = L at *
  have hsplit : 2 ^ L * 2 ^ (24 - (L + 1)) = 8388608 := by
    rw [← Nat.pow_add, show L + (24 - (L + 1)) = 23 by omega]
  have hsplit2 : 2 ^ (L + 1) * 2 ^ (24 - (L + 1)) = 16777216 := by
    rw [← Nat.pow_add, show L + 1 + (24 - (L + 1)) = 24 by omega]
  have hq1 : 8388608 ≤ M * 2 ^ (24 - (L + 1)) := by
    rw [← hsplit]; exact Nat.mul_le_mul_right _ hlo
  have hq2 : M * 2 ^ (24 - (L + 1)) < 16777216 := by
    rw [← hsplit2]; exact Nat.mul_lt_mul_of_pos_right hhi (Nat.two_pow_pos _)
  refine ⟨?_, hq1, hq2⟩
  simp only [roundFin, hL, hfl, hn, if_true]
  exact finish_normal neg _ _ hq1 hq2 he1 he2

/-- More than 24 bits: the result is `rne M k` at exponent `E + k` (`k = n - 24`),
    renormalized on carry. -/
theorem roundFin_large (t : Tininess) (neg : Bool) (M : Nat) (E : Int)
    (hn : 24 < Nat.log2 M + 1)
    (hfl : (t == .beforeRounding && decide ((Nat.log2 M : Int) + E < -126)) = false)
    (he1 : 1 ≤ E + ((Nat.log2 M + 1 - 24 : Nat) : Int) + 150)
    (he2 : E + ((Nat.log2 M + 1 - 24 : Nat) : Int) + 1 + 150 ≤ 254) :
    ∃ q e2, decode (roundFin t neg M E) = .fin neg q e2 ∧
      8388608 ≤ q ∧ q < 16777216 ∧
      E + ((Nat.log2 M + 1 - 24 : Nat) : Int) ≤ e2 ∧
      q * 2 ^ (e2 - (E + ((Nat.log2 M + 1 - 24 : Nat) : Int))).toNat =
        rne M (Nat.log2 M + 1 - 24) := by
  have hM : 0 < M := by
    rcases Nat.eq_zero_or_pos M with h | h
    · subst h; simp at hn
    · exact h
  obtain ⟨hlo, hhi⟩ := log2_bounds M hM
  have hge := rne_ge M (Nat.log2 M + 1 - 24)
  have hle := rne_le M (Nat.log2 M + 1 - 24)
  have hnot : ¬ (Nat.log2 M + 1 ≤ 24) := by omega
  generalize hL : Nat.log2 M = L at *
  generalize hk : L + 1 - 24 = k at *
  have hP : 0 < 2 ^ k := Nat.two_pow_pos k
  -- the truncated quotient has exactly 24 bits
  have hd1 : 2 ^ 23 * 2 ^ k = 2 ^ L := by rw [← Nat.pow_add]; congr 1; omega
  have hd2 : 2 ^ 24 * 2 ^ k = 2 ^ (L + 1) := by rw [← Nat.pow_add]; congr 1; omega
  have hq0lo : 8388608 ≤ M / 2 ^ k :=
    (Nat.le_div_iff_mul_le hP).2 (by rw [show (8388608 : Nat) = 2 ^ 23 by rfl, hd1]; exact hlo)
  have hq0hi : M / 2 ^ k < 16777216 :=
    (Nat.div_lt_iff_lt_mul hP).2 (by rw [show (16777216 : Nat) = 2 ^ 24 by rfl, hd2]; exact hhi)
  simp only [roundFin, hL, hfl, hnot, if_false, hk]
  by_cases hc : rne M k = 16777216
  · refine ⟨8388608, E + (k : Int) + 1, ?_, by omega, by omega, by omega, ?_⟩
    · simp only [hc, if_true]
      exact finish_normal neg _ _ (by omega) (by omega) (by omega) he2
    · rw [hc, show (E + (k : Int) + 1 - (E + (k : Int))).toNat = 1 by omega]
  · refine ⟨rne M k, E + (k : Int), ?_, by omega, by omega, by omega, ?_⟩
    · simp only [hc, if_false]
      exact finish_normal neg _ _ (by omega) (by omega) he1 (by omega)
    · rw [show (E + (k : Int) - (E + (k : Int))).toNat = 0 by omega]; simp

/-- **Nearest, ties to even, at 24 bits.** In the large case, the significand `q`
    chosen at the grid `2^(E+k)` is at least as close to `M` as any other multiple
    of `2^k`; on an exact tie it is even. -/
theorem roundFin_large_rne (M k q' : Nat) :
    ndist M (rne M k * 2 ^ k) ≤ ndist M (q' * 2 ^ k) ∧
    (2 * (M % 2 ^ k) = 2 ^ k → rne M k % 2 = 0) :=
  ⟨rne_nearest M k q', rne_tie_even M k⟩

/-- `roundV` on a nonzero finite value is `roundFin`. -/
theorem roundV_fin (t : Tininess) (p : Bool) (m : Nat) (e : Int) (hm : m ≠ 0) :
    roundV t (.fin p m e) = roundFin t p m e := by
  simp [roundV, hm]

-- Concrete readings (kernel-checked by `decide`): 2^24 + 1 is a tie at 24 bits and
-- goes to the even neighbour 2^24; 2^24 + 3 is a tie that goes up to 2^24 + 4.
example : decode (roundFin .afterRounding false 16777217 0) = .fin false 8388608 1 := by decide
example : decode (roundFin .afterRounding false 16777219 0) = .fin false 8388610 1 := by decide
-- the hypotheses of `roundFin_large` are satisfiable (non-vacuity witness)
example : ∃ q e2, decode (roundFin .afterRounding true 16777219 0) = .fin true q e2 ∧
    8388608 ≤ q ∧ q < 16777216 ∧ (0 : Int) + ((Nat.log2 16777219 + 1 - 24 : Nat) : Int) ≤ e2 ∧
    q * 2 ^ (e2 - (0 + ((Nat.log2 16777219 + 1 - 24 : Nat) : Int))).toNat =
      rne 16777219 (Nat.log2 16777219 + 1 - 24) :=
  roundFin_large .afterRounding true 16777219 0 (by decide) (by decide) (by decide) (by decide)

end Det.Binary32
