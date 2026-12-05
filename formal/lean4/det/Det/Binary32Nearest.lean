/-
  formal/lean4/det/Det/Binary32Nearest.lean

  Nearest across binades. `roundFin_large` rounds `M · 2^E` (bit length
  `n = 24 + k`) to `rne M k · 2^(E+k)`. This file shows that this value is at
  least as close to `M · 2^E` as **every** finite binary32 magnitude `q' · 2^e'`
  with `q' < 2^24` (normals, subnormals and zero alike), not only as the other
  multiples of `2^(E+k)`. Comparisons are done exactly in Nat at a common scale
  `S` at or below both exponents.

  The argument: a candidate whose exponent is at least `E + k` is a multiple of
  `2^(E+k)`, so `rne_nearest` applies; a candidate with a smaller exponent is
  below `2^23 · 2^(E+k) ≤ M · 2^E`, so it is no closer than `2^23 · 2^(E+k)`,
  which is itself a multiple. Same-sign magnitudes only: a candidate of the
  other sign is farther than zero, which is covered.

  Mathlib-free, no `sorry`, no custom axioms.
-/
import Det.Binary32Round

namespace Det.Binary32

/-- `rne` is invariant under scaling both the numerator and the step by `2^d`. -/
theorem rne_scale (M k d : Nat) : rne (M * 2 ^ d) (k + d) = rne M k := by
  have hd : 0 < 2 ^ d := Nat.two_pow_pos d
  have hpow : 2 ^ (k + d) = 2 ^ k * 2 ^ d := Nat.pow_add 2 k d
  have hdiv : M * 2 ^ d / (2 ^ k * 2 ^ d) = M / 2 ^ k := Nat.mul_div_mul_right _ _ hd
  have hmod : M * 2 ^ d % (2 ^ k * 2 ^ d) = M % 2 ^ k * 2 ^ d := Nat.mul_mod_mul_right _ _ _
  have hgt : (2 * (M % 2 ^ k * 2 ^ d) > 2 ^ k * 2 ^ d) ↔ (2 * (M % 2 ^ k) > 2 ^ k) := by
    rw [← Nat.mul_assoc]; exact Nat.mul_lt_mul_right hd
  have hlt : (2 * (M % 2 ^ k * 2 ^ d) < 2 ^ k * 2 ^ d) ↔ (2 * (M % 2 ^ k) < 2 ^ k) := by
    rw [← Nat.mul_assoc]; exact Nat.mul_lt_mul_right hd
  simp only [rne, hpow, hdiv, hmod]
  by_cases h1 : 2 * (M % 2 ^ k) > 2 ^ k
  · simp [h1, hgt.2 h1]
  · by_cases h2 : 2 * (M % 2 ^ k) < 2 ^ k
    · have h1' : ¬ (2 * (M % 2 ^ k * 2 ^ d) > 2 ^ k * 2 ^ d) := fun h => h1 (hgt.1 h)
      simp [h1, h1', h2, hlt.2 h2]
    · have h1' : ¬ (2 * (M % 2 ^ k * 2 ^ d) > 2 ^ k * 2 ^ d) := fun h => h1 (hgt.1 h)
      have h2' : ¬ (2 * (M % 2 ^ k * 2 ^ d) < 2 ^ k * 2 ^ d) := fun h => h2 (hlt.1 h)
      simp [h1, h1', h2, h2']

/-- On the 24-bit window, the RNE multiple beats every candidate that is a
    multiple of `2^k` or lies outside `(2^23 · 2^k, 2^24 · 2^k)`. -/
theorem rne_nearest_all (M k W : Nat) (hlo : 2 ^ 23 * 2 ^ k ≤ M) (hhi : M < 2 ^ 24 * 2 ^ k)
    (hW : 2 ^ k ∣ W ∨ W ≤ 2 ^ 23 * 2 ^ k ∨ 2 ^ 24 * 2 ^ k ≤ W) :
    ndist M (rne M k * 2 ^ k) ≤ ndist M W := by
  rcases hW with ⟨c, hc⟩ | hle | hge
  · rw [hc, Nat.mul_comm (2 ^ k) c]; exact rne_nearest M k c
  · have h := rne_nearest M k (2 ^ 23)
    have hA : ndist M (2 ^ 23 * 2 ^ k) = M - 2 ^ 23 * 2 ^ k := by simp [ndist, hlo]
    have hW : ndist M W = M - W := by simp [ndist]; omega
    rw [hA] at h; rw [hW]; omega
  · have h := rne_nearest M k (2 ^ 24)
    have hB : ndist M (2 ^ 24 * 2 ^ k) = 2 ^ 24 * 2 ^ k - M := by
      simp only [ndist]; split <;> omega
    have hW : ndist M W = W - M := by simp only [ndist]; split <;> omega
    rw [hB] at h; rw [hW]; omega

/-- **Nearest among all binary32 magnitudes.** Let `n = log2 M + 1 > 24` and
    `k = n - 24`, so `roundFin` returns the value `rne M k · 2^(E+k)`
    (`roundFin_large`). For every magnitude `q' · 2^e'` with `q' < 2^24` (any
    finite binary32 magnitude, normal or subnormal or zero), read exactly at a
    common scale `S ≤ E, e'`, the rounded value is at least as close to the
    exact value `M · 2^E` as the candidate. The scale hypotheses make the Nat
    readings exact (`(E - S).toNat = E - S`); the inequality itself holds for the
    Nat readings without them. -/
theorem roundFin_nearest_binary32 (M : Nat) (E S : Int) (hn : 24 < Nat.log2 M + 1)
    (_hS : S ≤ E) (q' : Nat) (e' : Int) (hq' : q' < 2 ^ 24) (_he' : S ≤ e') :
    ndist (M * 2 ^ (E - S).toNat)
        (rne M (Nat.log2 M + 1 - 24) * 2 ^ ((Nat.log2 M + 1 - 24) + (E - S).toNat)) ≤
      ndist (M * 2 ^ (E - S).toNat) (q' * 2 ^ (e' - S).toNat) := by
  have hM : 0 < M := by
    rcases Nat.eq_zero_or_pos M with h | h
    · subst h; simp at hn
    · exact h
  obtain ⟨hlo, hhi⟩ := log2_bounds M hM
  generalize hL : Nat.log2 M = L at *
  generalize hk : L + 1 - 24 = k at *
  generalize hd : (E - S).toNat = d
  have hpd : 0 < 2 ^ d := Nat.two_pow_pos d
  rw [← rne_scale M k d]
  apply rne_nearest_all
  · -- 2^23 · 2^(k+d) ≤ M · 2^d
    have : 2 ^ 23 * 2 ^ (k + d) = 2 ^ L * 2 ^ d := by
      rw [Nat.pow_add, ← Nat.mul_assoc, ← Nat.pow_add]; congr 2; omega
    rw [this]; exact Nat.mul_le_mul_right _ hlo
  · have : 2 ^ 24 * 2 ^ (k + d) = 2 ^ (L + 1) * 2 ^ d := by
      rw [Nat.pow_add, ← Nat.mul_assoc, ← Nat.pow_add]; congr 2; omega
    rw [this]; exact Nat.mul_lt_mul_of_pos_right hhi hpd
  · by_cases hhigh : k + d ≤ (e' - S).toNat
    · left
      exact Nat.dvd_trans (Nat.pow_dvd_pow 2 hhigh) (Nat.dvd_mul_left _ _)
    · right; left
      have hlt : (e' - S).toNat + 1 ≤ k + d := by omega
      have h1 : q' * 2 ^ (e' - S).toNat < 2 ^ 24 * 2 ^ (e' - S).toNat :=
        Nat.mul_lt_mul_of_pos_right hq' (Nat.two_pow_pos _)
      have h2 : 2 ^ 24 * 2 ^ (e' - S).toNat ≤ 2 ^ 23 * 2 ^ (k + d) := by
        rw [← Nat.pow_add, ← Nat.pow_add]
        exact Nat.pow_le_pow_right (by decide) (by omega)
      omega

-- Non-vacuity: 2^24 + 1 at E = 0 against the candidate 2^23 · 2^2, read at S = -1.
example : ndist (16777217 * 2 ^ ((0 : Int) - (-1)).toNat)
      (rne 16777217 (Nat.log2 16777217 + 1 - 24) *
        2 ^ ((Nat.log2 16777217 + 1 - 24) + ((0 : Int) - (-1)).toNat)) ≤
    ndist (16777217 * 2 ^ ((0 : Int) - (-1)).toNat) (8388608 * 2 ^ ((2 : Int) - (-1)).toNat) :=
  roundFin_nearest_binary32 16777217 0 (-1) (by decide) (by decide) 8388608 2 (by decide) (by decide)

end Det.Binary32
