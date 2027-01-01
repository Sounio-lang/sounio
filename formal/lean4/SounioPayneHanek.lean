-- formal/lean4/SounioPayneHanek.lean
import SounioIEEE754Spec

/-!
# Sounio.PayneHanek — Exact 4-Limb Integer Payne–Hanek `2/π` Reduction Proofs

Mathlib-free, `0` custom axioms, `0 sorry`, `0 native_decide`.

Proves constructively the exact algebraic and error-bound invariants of the
native x86-64 Payne–Hanek reduction in `self-hosted/native/math_trans.sio`
(`emit_builtin_mt_trig`, used by `sin`, `cos`, and `tan` for `|x| ≥ 2²⁸`):
  1. `payne_hanek_window_indices_in_bounds`: for all finite binary64 exponents
     `E ∈ [1051, 2046]`, `idx = (E - 1013) / 64` and `sh = (E - 1013) % 64`
     satisfy `idx + 4 ≤ 21 ∧ sh < 64` (inside the 22-word table `PH_PIO2[0..21]`).
  2. `payne_hanek_window_decomposition`: dropping words strictly above `2²`
     contributes an exact multiple of `4` to `x · (2/π)`, leaving the quadrant
     `q mod 4` and reduced fraction invariant.
  3. `payne_hanek_tail_bound`: for any binary64 significand `M < 2⁵³` and
     truncated tail `0 ≤ δ < 1`, the omitted fractional tail satisfies
     `0 ≤ M · δ · 2⁻²⁵⁴ < 2⁻²⁰¹`.
  4. `payne_hanek_kargl_headroom`: against Kargl's global worst-case binary64
     cancellation (`|f| ≥ 2⁻⁶²`, 61 bits cancelled), the tail error is strictly
     below `2⁻¹³⁹ · |f|` (33 bits beyond double-double `2⁻¹⁰⁶`, 86 bits beyond
     binary64 `2⁻⁵³`).
  5. `eight_u32_chunks_exact_reconstruction`: every `F < 2²⁵⁴` splits into 8
     unsigned 32-bit chunks (each strictly below `2⁵³`, hence exact under
     `cvtsi2sd`) whose scaled sum with `PH_SCALE[m] = 2^(-254 + 32*m)` equals
     `F · 2⁻²⁵⁴` identically.
  6. `half_bit_complement_identity`: when `2²⁵³ ≤ F ≤ 2²⁵⁴`, replacing `F` by
     `2²⁵⁴ - F` and incrementing `q mod 4` yields exact reduced fraction
     `-((2²⁵⁴ - F) · 2⁻²⁵⁴)` with magnitude `≤ 2⁻¹ = 1/2` (so `|r| ≤ π/4`).
-/

namespace Sounio.PayneHanek

open Sounio.IEEE754

private theorem two_pow_eq_pow2Rat (n : Nat) : ((2 ^ n : Nat) : Rat) = pow2Rat (n : Int) := by
  unfold pow2Rat
  rw [if_pos (by omega)]
  rfl

private theorem pow2Rat_0_eq : pow2Rat 0 = 1 := by
  unfold pow2Rat
  rw [if_pos (by omega)]
  rfl

private theorem rat_lt_of_le_of_lt {a b c : Rat} (hab : a ≤ b) (hbc : b < c) : a < c :=
  Rat.lt_of_le_of_ne (Rat.le_trans hab (Rat.le_of_lt hbc))
    (fun h => Rat.not_le.mpr hbc (h ▸ hab))

private theorem rat_lt_of_lt_of_le {a b c : Rat} (hab : a < b) (hbc : b ≤ c) : a < c :=
  Rat.lt_of_le_of_ne (Rat.le_trans (Rat.le_of_lt hab) hbc)
    (fun h => Rat.not_le.mpr hab (h ▸ hbc))

-- ============================================================================
-- §1. Table Index & Shift Bounds for Finite Binary64 (`2²⁸ ≤ |x| < 2¹⁰²⁴`)
-- ============================================================================

theorem payne_hanek_window_indices_in_bounds (E : Nat)
    (hlo : 1051 ≤ E) (hhi : E ≤ 2046) :
    let s := E - 1013
    let idx := s / 64
    let sh := s % 64
    38 ≤ s ∧ s ≤ 1033 ∧ idx + 4 ≤ 21 ∧ sh < 64 := by
  dsimp only
  omega

-- ============================================================================
-- §2. Exact Modular Window Decomposition
-- ============================================================================

theorem payne_hanek_window_decomposition (M H C : Nat) (delta : Rat) :
    let inv_pio2_scaled : Rat := (4 * H : Rat) + (C : Rat) * pow2Rat (-254) + delta * pow2Rat (-254)
    (M : Rat) * inv_pio2_scaled =
      ((4 * M * H : Nat) : Rat) + ((M * C : Nat) : Rat) * pow2Rat (-254) +
        (M : Rat) * delta * pow2Rat (-254) ∧
    (4 * M * H) % 4 = 0 := by
  dsimp only
  constructor
  · rw [Rat.mul_add, Rat.mul_add,
        ← Rat.mul_assoc (M : Rat) (C : Rat) (pow2Rat (-254)),
        ← Rat.mul_assoc (M : Rat) delta (pow2Rat (-254)),
        ← Rat.natCast_mul M C]
    congr 1
    congr 1
    have h4 : (4 : Rat) * (H : Rat) = ((4 * H : Nat) : Rat) := by
      rw [Rat.natCast_mul]; rfl
    rw [h4, ← Rat.natCast_mul, show M * (4 * H) = 4 * M * H by
      rw [← Nat.mul_assoc, Nat.mul_comm M 4]]
  · rw [Nat.mul_assoc]; exact Nat.mul_mod_right 4 (M * H)

-- ============================================================================
-- §3. Tail Truncation Bound & Kargl Worst-Case Headroom
-- ============================================================================

theorem payne_hanek_tail_bound {M : Nat} {delta : Rat}
    (hM : M < 2 ^ 53) (hd0 : 0 ≤ delta) (hd1 : delta < 1) :
    0 ≤ (M : Rat) * delta * pow2Rat (-254) ∧
    (M : Rat) * delta * pow2Rat (-254) < pow2Rat (-201) := by
  have hpow_pos : (0 : Rat) < pow2Rat (-254) := pow2Rat_pos (-254)
  have hpow_nn : (0 : Rat) ≤ pow2Rat (-254) := Rat.le_of_lt hpow_pos
  have hM_nn : (0 : Rat) ≤ (M : Rat) := Rat.natCast_nonneg
  constructor
  · exact Rat.mul_nonneg (Rat.mul_nonneg hM_nn hd0) hpow_nn
  · have hmd : (M : Rat) * delta ≤ (M : Rat) := by
      have h := Rat.mul_le_mul_of_nonneg_left (Rat.le_of_lt hd1) hM_nn
      rwa [Rat.mul_one] at h
    have hM_lt : (M : Rat) < pow2Rat 53 := by
      rw [show (53 : Int) = ((53 : Nat) : Int) from rfl, ← two_pow_eq_pow2Rat 53]
      exact Rat.natCast_lt_natCast.mpr hM
    have hprod_lt : (M : Rat) * delta < pow2Rat 53 := rat_lt_of_le_of_lt hmd hM_lt
    have hmul_lt := Rat.mul_lt_mul_of_pos_right hprod_lt hpow_pos
    rw [← pow2Rat_add, show (53 : Int) + (-254 : Int) = -201 by omega] at hmul_lt
    exact hmul_lt

theorem payne_hanek_kargl_headroom {tail_err f_abs : Rat}
    (h_tail : tail_err < pow2Rat (-201))
    (h_kargl : pow2Rat (-62) ≤ f_abs) :
    tail_err < pow2Rat (-139) * f_abs := by
  have hmul : pow2Rat (-139) * pow2Rat (-62) ≤ pow2Rat (-139) * f_abs :=
    Rat.mul_le_mul_of_nonneg_left h_kargl (pow2Rat_nonneg (-139))
  rw [← pow2Rat_add, show (-139 : Int) + (-62 : Int) = -201 by omega] at hmul
  exact rat_lt_of_lt_of_le h_tail hmul

-- ============================================================================
-- §4. Exact 8 × 32-Bit Chunk Reconstruction (Zero `cvtsi2sd` Rounding)
-- ============================================================================

def phChunk (F m : Nat) : Nat := (F / 2 ^ (32 * m)) % 2 ^ 32

theorem phChunk_lt_u32_and_f64_exact (F m : Nat) :
    phChunk F m < 2 ^ 32 ∧ phChunk F m < 2 ^ 53 := by
  have h32 : phChunk F m < 2 ^ 32 := Nat.mod_lt _ (Nat.two_pow_pos 32)
  exact ⟨h32, Nat.lt_trans h32 (Nat.pow_lt_pow_right (by decide : 1 < 2) (by decide : 32 < 53))⟩

private theorem div_mod_split (n k : Nat) : n = n % k + (n / k) * k := by
  have h := Nat.div_add_mod n k
  rw [Nat.add_comm, Nat.mul_comm] at h
  exact h.symm

private theorem ph_nat_split_8 (F : Nat) (hF : F < 2 ^ 254) :
    F = phChunk F 0 +
        phChunk F 1 * 2 ^ 32 +
        phChunk F 2 * 2 ^ 64 +
        phChunk F 3 * 2 ^ 96 +
        phChunk F 4 * 2 ^ 128 +
        phChunk F 5 * 2 ^ 160 +
        phChunk F 6 * 2 ^ 192 +
        phChunk F 7 * 2 ^ 224 := by
  have hstep : ∀ (a b : Nat), (F / 2 ^ a) / 2 ^ b = F / 2 ^ (a + b) := fun a b => by
    rw [Nat.div_div_eq_div_mul, ← Nat.pow_add]
  have hq0 := div_mod_split F (2 ^ 32)
  have hq1 := div_mod_split (F / 2 ^ 32) (2 ^ 32)
  have hq2 := div_mod_split (F / 2 ^ 64) (2 ^ 32)
  have hq3 := div_mod_split (F / 2 ^ 96) (2 ^ 32)
  have hq4 := div_mod_split (F / 2 ^ 128) (2 ^ 32)
  have hq5 := div_mod_split (F / 2 ^ 160) (2 ^ 32)
  have hq6 := div_mod_split (F / 2 ^ 192) (2 ^ 32)
  have htop_lt : F / 2 ^ 224 < 2 ^ 32 := by
    apply Nat.div_lt_of_lt_mul
    have h256 : 2 ^ 224 * 2 ^ 32 = 2 ^ 256 := by rw [← Nat.pow_add]
    rw [h256]
    exact Nat.lt_trans hF (Nat.pow_lt_pow_right (by decide : 1 < 2) (by decide : 254 < 256))
  have hq7 : F / 2 ^ 224 = (F / 2 ^ 224) % 2 ^ 32 := (Nat.mod_eq_of_lt htop_lt).symm
  rw [hstep 32 32] at hq1
  rw [hstep 64 32] at hq2
  rw [hstep 96 32] at hq3
  rw [hstep 128 32] at hq4
  rw [hstep 160 32] at hq5
  rw [hstep 192 32] at hq6
  unfold phChunk
  simp only [Nat.mul_zero, Nat.pow_zero, Nat.div_one,
             Nat.mul_one,
             show 32 * 2 = 64 by decide,
             show 32 * 3 = 96 by decide,
             show 32 * 4 = 128 by decide,
             show 32 * 5 = 160 by decide,
             show 32 * 6 = 192 by decide,
             show 32 * 7 = 224 by decide]
  rw [hq0, hq1, hq2, hq3, hq4, hq5, hq6, hq7]
  simp only [Nat.add_mul, Nat.mul_assoc]
  rw [show 2 ^ 32 * 2 ^ 32 = 2 ^ 64 by rw [← Nat.pow_add],
      show 2 ^ 32 * 2 ^ 64 = 2 ^ 96 by rw [← Nat.pow_add],
      show 2 ^ 32 * 2 ^ 96 = 2 ^ 128 by rw [← Nat.pow_add],
      show 2 ^ 32 * 2 ^ 128 = 2 ^ 160 by rw [← Nat.pow_add],
      show 2 ^ 32 * 2 ^ 160 = 2 ^ 192 by rw [← Nat.pow_add],
      show 2 ^ 32 * 2 ^ 192 = 2 ^ 224 by rw [← Nat.pow_add]]
  omega

theorem eight_u32_chunks_exact_reconstruction {F : Nat} (hF : F < 2 ^ 254) :
    (F : Rat) * pow2Rat (-254) =
      (phChunk F 0 : Rat) * pow2Rat (-254) +
      (phChunk F 1 : Rat) * pow2Rat (-222) +
      (phChunk F 2 : Rat) * pow2Rat (-190) +
      (phChunk F 3 : Rat) * pow2Rat (-158) +
      (phChunk F 4 : Rat) * pow2Rat (-126) +
      (phChunk F 5 : Rat) * pow2Rat (-94) +
      (phChunk F 6 : Rat) * pow2Rat (-62) +
      (phChunk F 7 : Rat) * pow2Rat (-30) := by
  have hsc : ∀ (c k : Nat) (e : Int), (k : Int) + (-254 : Int) = e →
      ((c * 2 ^ k : Nat) : Rat) * pow2Rat (-254) = (c : Rat) * pow2Rat e := by
    intro c k e he
    rw [Rat.natCast_mul, two_pow_eq_pow2Rat k, Rat.mul_assoc, ← pow2Rat_add, he]
  refine Eq.trans (congrArg (fun n : Nat => (n : Rat) * pow2Rat (-254)) (ph_nat_split_8 F hF)) ?_
  simp only [Rat.natCast_add, Rat.add_mul]
  rw [hsc (phChunk F 1) 32 (-222) (by omega),
      hsc (phChunk F 2) 64 (-190) (by omega),
      hsc (phChunk F 3) 96 (-158) (by omega),
      hsc (phChunk F 4) 128 (-126) (by omega),
      hsc (phChunk F 5) 160 (-94) (by omega),
      hsc (phChunk F 6) 192 (-62) (by omega),
      hsc (phChunk F 7) 224 (-30) (by omega)]

-- ============================================================================
-- §5. Half-Bit Complement Identity (`|f| ≤ 1/2`, hence `|r| ≤ π/4`)
-- ============================================================================

theorem half_bit_complement_identity {F : Nat}
    (hlo : 2 ^ 253 ≤ F) (hhi : F ≤ 2 ^ 254) :
    (F : Rat) * pow2Rat (-254) - 1 =
      -(((2 ^ 254 - F : Nat) : Rat) * pow2Rat (-254)) ∧
    0 ≤ ((2 ^ 254 - F : Nat) : Rat) * pow2Rat (-254) ∧
    ((2 ^ 254 - F : Nat) : Rat) * pow2Rat (-254) ≤ pow2Rat (-1) := by
  have hone : ((2 ^ 254 : Nat) : Rat) * pow2Rat (-254) = 1 := by
    rw [two_pow_eq_pow2Rat 254, ← pow2Rat_add,
        show ((254 : Nat) : Int) + (-254 : Int) = 0 by omega, pow2Rat_0_eq]
  have hsum : ((2 ^ 254 - F : Nat) : Rat) + (F : Rat) = ((2 ^ 254 : Nat) : Rat) := by
    rw [← Rat.natCast_add, Nat.sub_add_cancel hhi]
  refine ⟨?_, ?_, ?_⟩
  · have hadd : ((2 ^ 254 - F : Nat) : Rat) * pow2Rat (-254) + (F : Rat) * pow2Rat (-254) = 1 := by
      rw [← Rat.add_mul, hsum, hone]
    rw [← hadd, Rat.sub_eq_add_neg, Rat.neg_add, ← Rat.add_assoc,
        Rat.add_comm ((F : Rat) * pow2Rat (-254)), Rat.add_assoc,
        Rat.add_neg_cancel, Rat.add_zero]
  · exact Rat.mul_nonneg Rat.natCast_nonneg (pow2Rat_nonneg (-254))
  · have hsub_le : 2 ^ 254 - F ≤ 2 ^ 253 := by
      have h254 : 2 ^ 254 = 2 ^ 253 + 2 ^ 253 := by rw [Nat.pow_succ, Nat.mul_two]
      omega
    have hmul := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr hsub_le) (pow2Rat_nonneg (-254))
    rw [two_pow_eq_pow2Rat 253, ← pow2Rat_add,
        show ((253 : Nat) : Int) + (-254 : Int) = -1 by omega] at hmul
    exact hmul

end Sounio.PayneHanek
