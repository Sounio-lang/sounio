import Init.Data.List.Perm
import Init.Grind.Ordered.Ring
import SCTriadIntegrity

/-!
  SCZeroAxiomDotSyndrome.lean — ADR-048 Pillars 2 & 3 Core CI Mechanization (`0` axioms, `0` sorry)

  Pillar 2 (`Kulisch144` Exact 144-Limb Radix-`2^30` Binary64 Dot-Product Superaccumulator):
    1. `mant53_four_chunk15_split_exact`: Exact 4×15-bit decomposition of 53-bit significands.
    2. `prod106_four_limb30_exact`: Exact 106-bit product via 4-chunk convolution into 4 radix-`2^30` limbs.
    3. `dot_five_limb_shift_exact`: Exact 5-limb barrel shift into radix-`2^30` digits (`< 2^60`).
    4. `dot_limb_index_in_bounds`: `(sh_a + sh_b) / 30 + 4 ≤ 140 < 144` for all finite Binary64 pairs.
    5. `f64_dot_five_limb_split_exact`: `val144 (addDotBits144 zero144 a b) = f64DotScaledInt a b`.
    6. `kulisch144_no_i64_overflow_2p32`, `kulisch144_merge_comm`, `kulisch144_merge_assoc`, `kulisch144_merge_val_hom`, `kulisch144_dot_tree_invariance`.

  Pillar 3 (Audited Syndrome TMR: `tmrVote64`, `tmrSyndrome64`, `tmrStatus64`):
    7. `tmr_clean_status_zero`: Clean lanes produce `vote = v`, `syndrome = 0#64`, `status = 0`.
    8. `tmr_single_fault_masked_and_flagged`: Any single-lane 64-bit upset `e ≠ 0#64` produces `vote = v`, `syndrome ≠ 0#64`, `status = 1`.
    9. `tmr_double_distinct_fault_detected_status_two`: Pairwise-distinct double upsets always trigger `status = 2` and `syndrome ≠ 0#64`.
   10. `tmr_double_colliding_fault_impossibility`: Identical two-lane corruption corrupts `tmrVote64` (`E414`).
-/

namespace Sounio.SCZeroAxiomDotSyndrome

open Sounio.SCTriadIntegrity

/-! ## Pillar 2: Exact 144-Limb Radix-`2^30` Binary64 Dot-Product Superaccumulator -/

def LIMB_COUNT_DOT : Nat := 144
def CHUNK15_BASE : Nat := 2 ^ 15

abbrev Kulisch144 := Fin LIMB_COUNT_DOT → Int

def zero144 : Kulisch144 := fun _ => 0

def merge144 (a b : Kulisch144) : Kulisch144 := fun c => a c + b c

def limbWeight144 (c : Fin LIMB_COUNT_DOT) : Int :=
  Int.ofNat (LIMB_BASE64 ^ c.val)

def val144 (a : Kulisch144) : Int :=
  listSumInt ((List.finRange LIMB_COUNT_DOT).map fun c => a c * limbWeight144 c)

@[simp]
theorem val144_zero : val144 zero144 = 0 := by
  unfold val144 zero144
  have hzero : ((List.finRange LIMB_COUNT_DOT).map fun c => (0 : Int) * limbWeight144 c) =
      (List.finRange LIMB_COUNT_DOT).map (fun _ => (0 : Int)) := by
    refine List.map_congr_left ?_
    intro c _
    exact Int.zero_mul _
  rw [hzero, listSumInt_map_zero]

theorem kulisch144_merge_comm (a b : Kulisch144) : merge144 a b = merge144 b a := by
  funext c
  exact Int.add_comm (a c) (b c)

theorem kulisch144_merge_assoc (a b c : Kulisch144) :
    merge144 (merge144 a b) c = merge144 a (merge144 b c) := by
  funext k
  exact Int.add_assoc (a k) (b k) (c k)

theorem kulisch144_merge_zero_left (a : Kulisch144) : merge144 zero144 a = a := by
  funext k
  exact Int.zero_add (a k)

theorem kulisch144_merge_val_hom (a b : Kulisch144) :
    val144 (merge144 a b) = val144 a + val144 b := by
  unfold val144 merge144
  have heq :
      ((List.finRange LIMB_COUNT_DOT).map fun c => (a c + b c) * limbWeight144 c) =
      ((List.finRange LIMB_COUNT_DOT).map fun c => a c * limbWeight144 c + b c * limbWeight144 c) := by
    refine List.map_congr_left ?_
    intro c _
    exact Int.add_mul (a c) (b c) (limbWeight144 c)
  rw [heq, listSumInt_map_add]

def unitLimb144 (idx : Nat) (v : Int) : Kulisch144 :=
  fun c => if c.val = idx then v else 0

theorem val144_unitLimb {idx : Nat} (hidx : idx < LIMB_COUNT_DOT) (v : Int) :
    val144 (unitLimb144 idx v) = v * Int.ofNat (LIMB_BASE64 ^ idx) := by
  unfold val144 unitLimb144 limbWeight144
  let t : Fin LIMB_COUNT_DOT := ⟨idx, hidx⟩
  have hcongr :
      ((List.finRange LIMB_COUNT_DOT).map fun c => (if c.val = idx then v else 0) * Int.ofNat (LIMB_BASE64 ^ c.val)) =
      ((List.finRange LIMB_COUNT_DOT).map fun c => (if c = t then v else 0) * Int.ofNat (LIMB_BASE64 ^ c.val)) := by
    refine List.map_congr_left ?_
    intro c _
    by_cases hc : c = t
    · subst hc; simp [t]
    · have hne : c.val ≠ idx := fun hv => hc (Fin.ext hv)
      simp [hc, hne]
  rw [hcongr]
  have hnd : (List.finRange LIMB_COUNT_DOT).Nodup := List.nodup_finRange LIMB_COUNT_DOT
  have hmem : t ∈ List.finRange LIMB_COUNT_DOT := List.mem_finRange t
  exact listSumInt_map_ite v (fun c => Int.ofNat (LIMB_BASE64 ^ c.val)) t (List.finRange LIMB_COUNT_DOT) hnd hmem

theorem mant53_four_chunk15_split_exact (m : Nat) (hm : m < 2 ^ 53) :
    let a0 := m % CHUNK15_BASE
    let q1 := m / CHUNK15_BASE
    let a1 := q1 % CHUNK15_BASE
    let q2 := q1 / CHUNK15_BASE
    let a2 := q2 % CHUNK15_BASE
    let a3 := q2 / CHUNK15_BASE
    a0 < 2 ^ 15 ∧ a1 < 2 ^ 15 ∧ a2 < 2 ^ 15 ∧ a3 < 2 ^ 8 ∧
    a0 + a1 * 2 ^ 15 + a2 * 2 ^ 30 + a3 * 2 ^ 45 = m := by
  unfold CHUNK15_BASE
  omega

private theorem mul_pow_pair (x k1 y k2 : Nat) :
    (x * k1) * (y * k2) = (x * y) * (k1 * k2) := by
  calc (x * k1) * (y * k2) = x * (k1 * (y * k2)) := Nat.mul_assoc _ _ _
    _ = x * ((y * k2) * k1) := by rw [Nat.mul_comm k1 (y * k2)]
    _ = x * (y * (k2 * k1)) := by rw [Nat.mul_assoc]
    _ = x * (y * (k1 * k2)) := by rw [Nat.mul_comm k2 k1]
    _ = (x * y) * (k1 * k2) := (Nat.mul_assoc _ _ _).symm

private theorem mul_pow_right (x y k : Nat) :
    x * (y * k) = (x * y) * k :=
  (Nat.mul_assoc x y k).symm

private theorem mul_pow_left (x k y : Nat) :
    (x * k) * y = (x * y) * k := by
  rw [Nat.mul_assoc, Nat.mul_comm k y, ← Nat.mul_assoc]

private theorem conv4_carry_exact (u0 u1 u2 u3 u4 u5 u6 : Nat) :
    let t0 := u0 + (u1 % 2 ^ 15) * 2 ^ 15
    let p0 := t0 % 2 ^ 30
    let t1 := t0 / 2 ^ 30 + (u1 / 2 ^ 15) + u2 + (u3 % 2 ^ 15) * 2 ^ 15
    let p1 := t1 % 2 ^ 30
    let t2 := t1 / 2 ^ 30 + (u3 / 2 ^ 15) + u4 + (u5 % 2 ^ 15) * 2 ^ 15
    let p2 := t2 % 2 ^ 30
    let p3 := t2 / 2 ^ 30 + (u5 / 2 ^ 15) + u6
    p0 + p1 * 2 ^ 30 + p2 * 2 ^ 60 + p3 * 2 ^ 90 =
      u0 + u1 * 2 ^ 15 + u2 * 2 ^ 30 + u3 * 2 ^ 45 + u4 * 2 ^ 60 + u5 * 2 ^ 75 + u6 * 2 ^ 90 := by
  omega

def prod106Limbs (ma mb : Nat) : Nat × Nat × Nat × Nat :=
  let a0 := ma % 2 ^ 15
  let q1 := ma / 2 ^ 15
  let a1 := q1 % 2 ^ 15
  let q2 := q1 / 2 ^ 15
  let a2 := q2 % 2 ^ 15
  let a3 := q2 / 2 ^ 15
  let b0 := mb % 2 ^ 15
  let r1 := mb / 2 ^ 15
  let b1 := r1 % 2 ^ 15
  let r2 := r1 / 2 ^ 15
  let b2 := r2 % 2 ^ 15
  let b3 := r2 / 2 ^ 15
  let u0 := a0 * b0
  let u1 := a0 * b1 + a1 * b0
  let u2 := a0 * b2 + a1 * b1 + a2 * b0
  let u3 := a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0
  let u4 := a1 * b3 + a2 * b2 + a3 * b1
  let u5 := a2 * b3 + a3 * b2
  let u6 := a3 * b3
  let t0 := u0 + (u1 % 2 ^ 15) * 2 ^ 15
  let p0 := t0 % 2 ^ 30
  let t1 := t0 / 2 ^ 30 + (u1 / 2 ^ 15) + u2 + (u3 % 2 ^ 15) * 2 ^ 15
  let p1 := t1 % 2 ^ 30
  let t2 := t1 / 2 ^ 30 + (u3 / 2 ^ 15) + u4 + (u5 % 2 ^ 15) * 2 ^ 15
  let p2 := t2 % 2 ^ 30
  let p3 := t2 / 2 ^ 30 + (u5 / 2 ^ 15) + u6
  (p0, p1, p2, p3)

private theorem hmul_lt_nat {x y bx by_ : Nat} (hx : x < bx) (hy : y < by_) : x * y < bx * by_ := by
  have hbx : 0 < bx := by omega
  have hby : 0 < by_ := by omega
  by_cases hy0 : y = 0
  · subst hy0
    rw [Nat.mul_zero]
    exact Nat.mul_pos hbx hby
  · have hypos : 0 < y := by omega
    exact Nat.lt_trans (Nat.mul_lt_mul_of_pos_right hx hypos) (Nat.mul_lt_mul_of_pos_left hy hbx)

theorem prod106_four_limb30_exact (ma mb : Nat) (ha : ma < 2 ^ 53) (hb : mb < 2 ^ 53) :
    let (p0, p1, p2, p3) := prod106Limbs ma mb
    p0 < 2 ^ 30 ∧ p1 < 2 ^ 30 ∧ p2 < 2 ^ 30 ∧ p3 < 2 ^ 16 ∧
    p0 + p1 * 2 ^ 30 + p2 * 2 ^ 60 + p3 * 2 ^ 90 = ma * mb := by
  unfold prod106Limbs
  dsimp only
  let a0 := ma % 2 ^ 15
  let a1 := (ma / 2 ^ 15) % 2 ^ 15
  let a2 := (ma / 2 ^ 15 / 2 ^ 15) % 2 ^ 15
  let a3 := ma / 2 ^ 15 / 2 ^ 15 / 2 ^ 15
  let b0 := mb % 2 ^ 15
  let b1 := (mb / 2 ^ 15) % 2 ^ 15
  let b2 := (mb / 2 ^ 15 / 2 ^ 15) % 2 ^ 15
  let b3 := mb / 2 ^ 15 / 2 ^ 15 / 2 ^ 15
  have hma_eq : ma = a0 + a1 * 2 ^ 15 + a2 * 2 ^ 30 + a3 * 2 ^ 45 := by omega
  have hmb_eq : mb = b0 + b1 * 2 ^ 15 + b2 * 2 ^ 30 + b3 * 2 ^ 45 := by omega
  have hexpand : ma * mb =
      (a0 * b0) +
      (a0 * b1 + a1 * b0) * 2 ^ 15 +
      (a0 * b2 + a1 * b1 + a2 * b0) * 2 ^ 30 +
      (a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0) * 2 ^ 45 +
      (a1 * b3 + a2 * b2 + a3 * b1) * 2 ^ 60 +
      (a2 * b3 + a3 * b2) * 2 ^ 75 +
      (a3 * b3) * 2 ^ 90 := by
    rw [show ma * mb = (a0 + a1 * 2 ^ 15 + a2 * 2 ^ 30 + a3 * 2 ^ 45) *
        (b0 + b1 * 2 ^ 15 + b2 * 2 ^ 30 + b3 * 2 ^ 45) by rw [hma_eq, hmb_eq]]
    simp only [Nat.add_mul, Nat.mul_add]
    rw [mul_pow_pair a1 _ b1, mul_pow_pair a1 _ b2, mul_pow_pair a1 _ b3,
        mul_pow_pair a2 _ b1, mul_pow_pair a2 _ b2, mul_pow_pair a2 _ b3,
        mul_pow_pair a3 _ b1, mul_pow_pair a3 _ b2, mul_pow_pair a3 _ b3,
        mul_pow_right a0 b1, mul_pow_right a0 b2, mul_pow_right a0 b3,
        mul_pow_left a1 _ b0, mul_pow_left a2 _ b0, mul_pow_left a3 _ b0]
    omega
  have hrecon :
      ((a0 * b0 + (a0 * b1 + a1 * b0) % 2 ^ 15 * 2 ^ 15) % 2 ^ 30) +
      (((a0 * b0 + (a0 * b1 + a1 * b0) % 2 ^ 15 * 2 ^ 15) / 2 ^ 30 +
        (a0 * b1 + a1 * b0) / 2 ^ 15 + (a0 * b2 + a1 * b1 + a2 * b0) +
        (a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0) % 2 ^ 15 * 2 ^ 15) % 2 ^ 30) * 2 ^ 30 +
      ((((a0 * b0 + (a0 * b1 + a1 * b0) % 2 ^ 15 * 2 ^ 15) / 2 ^ 30 +
          (a0 * b1 + a1 * b0) / 2 ^ 15 + (a0 * b2 + a1 * b1 + a2 * b0) +
          (a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0) % 2 ^ 15 * 2 ^ 15) / 2 ^ 30 +
        (a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0) / 2 ^ 15 + (a1 * b3 + a2 * b2 + a3 * b1) +
        (a2 * b3 + a3 * b2) % 2 ^ 15 * 2 ^ 15) % 2 ^ 30) * 2 ^ 60 +
      ((((a0 * b0 + (a0 * b1 + a1 * b0) % 2 ^ 15 * 2 ^ 15) / 2 ^ 30 +
          (a0 * b1 + a1 * b0) / 2 ^ 15 + (a0 * b2 + a1 * b1 + a2 * b0) +
          (a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0) % 2 ^ 15 * 2 ^ 15) / 2 ^ 30 +
        (a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0) / 2 ^ 15 + (a1 * b3 + a2 * b2 + a3 * b1) +
        (a2 * b3 + a3 * b2) % 2 ^ 15 * 2 ^ 15) / 2 ^ 30 +
        (a2 * b3 + a3 * b2) / 2 ^ 15 + a3 * b3) * 2 ^ 90 = ma * mb := by
    rw [conv4_carry_exact (a0 * b0) (a0 * b1 + a1 * b0) (a0 * b2 + a1 * b1 + a2 * b0)
          (a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0) (a1 * b3 + a2 * b2 + a3 * b1)
          (a2 * b3 + a3 * b2) (a3 * b3)]
    exact hexpand.symm
  have hprod_lt : ma * mb < 2 ^ 106 := by
    have h1 := hmul_lt_nat ha hb
    have h106 : 2 ^ 53 * 2 ^ 53 = 2 ^ 106 := by decide
    omega
  dsimp only [a0, a1, a2, a3, b0, b1, b2, b3] at hrecon
  refine ⟨Nat.mod_lt _ (by decide), Nat.mod_lt _ (by decide), Nat.mod_lt _ (by decide), ?_, hrecon⟩
  omega

def dotFiveLimbs (p0 p1 p2 p3 rem : Nat) : Nat × Nat × Nat × Nat × Nat :=
  let s0 := p0 * 2 ^ rem
  let d0 := s0 % LIMB_BASE64
  let s1 := s0 / LIMB_BASE64 + p1 * 2 ^ rem
  let d1 := s1 % LIMB_BASE64
  let s2 := s1 / LIMB_BASE64 + p2 * 2 ^ rem
  let d2 := s2 % LIMB_BASE64
  let s3 := s2 / LIMB_BASE64 + p3 * 2 ^ rem
  let d3 := s3 % LIMB_BASE64
  let d4 := s3 / LIMB_BASE64
  (d0, d1, d2, d3, d4)

theorem dot_five_limb_shift_exact (p0 p1 p2 p3 rem : Nat)
    (hp0 : p0 < 2 ^ 30) (hp1 : p1 < 2 ^ 30) (hp2 : p2 < 2 ^ 30)
    (hp3 : p3 < 2 ^ 16) (hrem : rem < 30) :
    let (d0, d1, d2, d3, d4) := dotFiveLimbs p0 p1 p2 p3 rem
    d0 < 2 ^ 30 ∧ d1 < 2 ^ 30 ∧ d2 < 2 ^ 30 ∧ d3 < 2 ^ 30 ∧ d4 < 2 ^ 16 ∧
    p0 * 2 ^ rem < 2 ^ 59 ∧
    p1 * 2 ^ rem < 2 ^ 59 ∧
    p2 * 2 ^ rem < 2 ^ 59 ∧
    p3 * 2 ^ rem < 2 ^ 45 ∧
    d0 + d1 * 2 ^ 30 + d2 * 2 ^ 60 + d3 * 2 ^ 90 + d4 * 2 ^ 120 =
      (p0 + p1 * 2 ^ 30 + p2 * 2 ^ 60 + p3 * 2 ^ 90) * 2 ^ rem := by
  unfold dotFiveLimbs LIMB_BASE64
  dsimp only
  have hpow : 2 ^ rem ≤ 2 ^ 29 := Nat.pow_le_pow_right (by decide) (by omega)
  have hs0 : p0 * 2 ^ rem < 2 ^ 59 := by
    have h1 := hmul_lt_nat hp0 (Nat.lt_of_le_of_lt hpow (by decide : 2 ^ 29 < 2 ^ 30))
    have h2 : p0 * 2 ^ rem ≤ (2 ^ 30 - 1) * 2 ^ 29 := Nat.mul_le_mul (Nat.le_pred_of_lt hp0) hpow
    have h3 : (2 ^ 30 - 1) * 2 ^ 29 < 2 ^ 59 := by decide
    exact Nat.lt_of_le_of_lt h2 h3
  have hs1 : p1 * 2 ^ rem < 2 ^ 59 := by
    have h2 : p1 * 2 ^ rem ≤ (2 ^ 30 - 1) * 2 ^ 29 := Nat.mul_le_mul (Nat.le_pred_of_lt hp1) hpow
    have h3 : (2 ^ 30 - 1) * 2 ^ 29 < 2 ^ 59 := by decide
    exact Nat.lt_of_le_of_lt h2 h3
  have hs2 : p2 * 2 ^ rem < 2 ^ 59 := by
    have h2 : p2 * 2 ^ rem ≤ (2 ^ 30 - 1) * 2 ^ 29 := Nat.mul_le_mul (Nat.le_pred_of_lt hp2) hpow
    have h3 : (2 ^ 30 - 1) * 2 ^ 29 < 2 ^ 59 := by decide
    exact Nat.lt_of_le_of_lt h2 h3
  have hs3 : p3 * 2 ^ rem < 2 ^ 45 := by
    have h2 : p3 * 2 ^ rem ≤ (2 ^ 16 - 1) * 2 ^ 29 := Nat.mul_le_mul (Nat.le_pred_of_lt hp3) hpow
    have h3 : (2 ^ 16 - 1) * 2 ^ 29 < 2 ^ 45 := by decide
    exact Nat.lt_of_le_of_lt h2 h3
  have hrecon :
      ((p0 * 2 ^ rem) % 2 ^ 30) +
      (((p0 * 2 ^ rem) / 2 ^ 30 + p1 * 2 ^ rem) % 2 ^ 30) * 2 ^ 30 +
      ((((p0 * 2 ^ rem) / 2 ^ 30 + p1 * 2 ^ rem) / 2 ^ 30 + p2 * 2 ^ rem) % 2 ^ 30) * 2 ^ 60 +
      (((((p0 * 2 ^ rem) / 2 ^ 30 + p1 * 2 ^ rem) / 2 ^ 30 + p2 * 2 ^ rem) / 2 ^ 30 + p3 * 2 ^ rem) % 2 ^ 30) * 2 ^ 90 +
      (((((p0 * 2 ^ rem) / 2 ^ 30 + p1 * 2 ^ rem) / 2 ^ 30 + p2 * 2 ^ rem) / 2 ^ 30 + p3 * 2 ^ rem) / 2 ^ 30) * 2 ^ 120 =
      (p0 + p1 * 2 ^ 30 + p2 * 2 ^ 60 + p3 * 2 ^ 90) * 2 ^ rem := by
    rw [Nat.add_mul, Nat.add_mul, Nat.add_mul, mul_pow_left p1, mul_pow_left p2, mul_pow_left p3]
    omega
  refine ⟨Nat.mod_lt _ (by decide), Nat.mod_lt _ (by decide), Nat.mod_lt _ (by decide),
    Nat.mod_lt _ (by decide), ?_, hs0, hs1, hs2, hs3, hrecon⟩
  omega

theorem dot_limb_index_in_bounds (sh_a sh_b : Nat) (ha : sh_a ≤ 2045) (hb : sh_b ≤ 2045) :
    (sh_a + sh_b) / 30 + 4 ≤ 140 ∧ (sh_a + sh_b) / 30 + 4 < LIMB_COUNT_DOT := by
  unfold LIMB_COUNT_DOT
  omega

def f64DotScaledInt (a b : FiniteF64) : Int :=
  f64SignMul (xor a.sign b.sign) * Int.ofNat (f64Mant a * f64Mant b * 2 ^ (f64Shift a + f64Shift b))

def f64DotTerm144 (a b : FiniteF64) : Kulisch144 :=
  let sh := f64Shift a + f64Shift b
  let c0 := sh / 30
  let rem := sh % 30
  let (p0, p1, p2, p3) := prod106Limbs (f64Mant a) (f64Mant b)
  let (d0, d1, d2, d3, d4) := dotFiveLimbs p0 p1 p2 p3 rem
  let s := f64SignMul (xor a.sign b.sign)
  merge144 (unitLimb144 c0 (s * Int.ofNat d0))
    (merge144 (unitLimb144 (c0 + 1) (s * Int.ofNat d1))
      (merge144 (unitLimb144 (c0 + 2) (s * Int.ofNat d2))
        (merge144 (unitLimb144 (c0 + 3) (s * Int.ofNat d3))
                  (unitLimb144 (c0 + 4) (s * Int.ofNat d4)))))

def addDotBits144 (acc : Kulisch144) (a b : FiniteF64) : Kulisch144 :=
  merge144 acc (f64DotTerm144 a b)

theorem f64_dot_five_limb_split_exact (a b : FiniteF64) :
    val144 (addDotBits144 zero144 a b) = f64DotScaledInt a b := by
  unfold addDotBits144
  rw [kulisch144_merge_zero_left]
  unfold f64DotTerm144 f64DotScaledInt
  have hsha := f64Shift_le_2045 a
  have hshb := f64Shift_le_2045 b
  have hbd := dot_limb_index_in_bounds (f64Shift a) (f64Shift b) hsha hshb
  let sh := f64Shift a + f64Shift b
  let c0 := sh / 30
  let rem := sh % 30
  have hc0 : c0 < LIMB_COUNT_DOT := by omega
  have hc1 : c0 + 1 < LIMB_COUNT_DOT := by omega
  have hc2 : c0 + 2 < LIMB_COUNT_DOT := by omega
  have hc3 : c0 + 3 < LIMB_COUNT_DOT := by omega
  have hc4 : c0 + 4 < LIMB_COUNT_DOT := by omega
  let pl := prod106Limbs (f64Mant a) (f64Mant b)
  have hp : pl.1 < 2 ^ 30 ∧ pl.2.1 < 2 ^ 30 ∧ pl.2.2.1 < 2 ^ 30 ∧ pl.2.2.2 < 2 ^ 16 ∧
      pl.1 + pl.2.1 * 2 ^ 30 + pl.2.2.1 * 2 ^ 60 + pl.2.2.2 * 2 ^ 90 = f64Mant a * f64Mant b :=
    prod106_four_limb30_exact (f64Mant a) (f64Mant b) (f64Mant_lt a) (f64Mant_lt b)
  rcases hp with ⟨hp0, hp1, hp2, hp3, hprod_eq⟩
  have hrem_lt : rem < 30 := Nat.mod_lt _ (by decide)
  let dl := dotFiveLimbs pl.1 pl.2.1 pl.2.2.1 pl.2.2.2 rem
  have hdl : dl.1 < 2 ^ 30 ∧ dl.2.1 < 2 ^ 30 ∧ dl.2.2.1 < 2 ^ 30 ∧ dl.2.2.2.1 < 2 ^ 30 ∧ dl.2.2.2.2 < 2 ^ 16 ∧
      pl.1 * 2 ^ rem < 2 ^ 59 ∧ pl.2.1 * 2 ^ rem < 2 ^ 59 ∧ pl.2.2.1 * 2 ^ rem < 2 ^ 59 ∧ pl.2.2.2 * 2 ^ rem < 2 ^ 45 ∧
      dl.1 + dl.2.1 * 2 ^ 30 + dl.2.2.1 * 2 ^ 60 + dl.2.2.2.1 * 2 ^ 90 + dl.2.2.2.2 * 2 ^ 120 =
        (pl.1 + pl.2.1 * 2 ^ 30 + pl.2.2.1 * 2 ^ 60 + pl.2.2.2 * 2 ^ 90) * 2 ^ rem :=
    dot_five_limb_shift_exact pl.1 pl.2.1 pl.2.2.1 pl.2.2.2 rem hp0 hp1 hp2 hp3 hrem_lt
  rcases hdl with ⟨_, _, _, _, _, _, _, _, _, hshift_eq⟩
  let s := f64SignMul (xor a.sign b.sign)
  change val144
    (merge144 (unitLimb144 c0 (s * Int.ofNat dl.1))
      (merge144 (unitLimb144 (c0 + 1) (s * Int.ofNat dl.2.1))
        (merge144 (unitLimb144 (c0 + 2) (s * Int.ofNat dl.2.2.1))
          (merge144 (unitLimb144 (c0 + 3) (s * Int.ofNat dl.2.2.2.1))
                    (unitLimb144 (c0 + 4) (s * Int.ofNat dl.2.2.2.2)))))) =
    s * Int.ofNat (f64Mant a * f64Mant b * 2 ^ sh)
  rw [kulisch144_merge_val_hom, kulisch144_merge_val_hom, kulisch144_merge_val_hom,
      kulisch144_merge_val_hom, val144_unitLimb hc0, val144_unitLimb hc1,
      val144_unitLimb hc2, val144_unitLimb hc3, val144_unitLimb hc4]
  have hsh_decomp : sh = c0 * 30 + rem := (Nat.div_add_mod sh 30).symm.trans (by rw [Nat.mul_comm])
  have hpow_sh : 2 ^ sh = LIMB_BASE64 ^ c0 * 2 ^ rem := by
    have hmul30 : LIMB_BASE64 ^ c0 = 2 ^ (c0 * 30) := by
      unfold LIMB_BASE64; rw [← Nat.pow_mul, Nat.mul_comm 30 c0]
    rw [hmul30, ← Nat.pow_add, ← hsh_decomp]
  have hb1 : LIMB_BASE64 ^ (c0 + 1) = LIMB_BASE64 ^ c0 * 2 ^ 30 := by
    rw [Nat.pow_succ]; rfl
  have hb2 : LIMB_BASE64 ^ (c0 + 2) = LIMB_BASE64 ^ c0 * 2 ^ 60 := by
    rw [Nat.pow_succ, hb1, Nat.mul_assoc]; congr 1
  have hb3 : LIMB_BASE64 ^ (c0 + 3) = LIMB_BASE64 ^ c0 * 2 ^ 90 := by
    rw [Nat.pow_succ, hb2, Nat.mul_assoc]; congr 1
  have hb4 : LIMB_BASE64 ^ (c0 + 4) = LIMB_BASE64 ^ c0 * 2 ^ 120 := by
    rw [Nat.pow_succ, hb3, Nat.mul_assoc]; congr 1
  have hnat_eq :
      dl.1 * LIMB_BASE64 ^ c0 +
      dl.2.1 * LIMB_BASE64 ^ (c0 + 1) +
      dl.2.2.1 * LIMB_BASE64 ^ (c0 + 2) +
      dl.2.2.2.1 * LIMB_BASE64 ^ (c0 + 3) +
      dl.2.2.2.2 * LIMB_BASE64 ^ (c0 + 4) =
      f64Mant a * f64Mant b * 2 ^ sh := by
    rw [hb1, hb2, hb3, hb4]
    calc dl.1 * LIMB_BASE64 ^ c0 +
         dl.2.1 * (LIMB_BASE64 ^ c0 * 2 ^ 30) +
         dl.2.2.1 * (LIMB_BASE64 ^ c0 * 2 ^ 60) +
         dl.2.2.2.1 * (LIMB_BASE64 ^ c0 * 2 ^ 90) +
         dl.2.2.2.2 * (LIMB_BASE64 ^ c0 * 2 ^ 120)
        = (dl.1 + dl.2.1 * 2 ^ 30 + dl.2.2.1 * 2 ^ 60 + dl.2.2.2.1 * 2 ^ 90 + dl.2.2.2.2 * 2 ^ 120) *
            LIMB_BASE64 ^ c0 := by
          simp only [Nat.add_mul, mul_pow_right, mul_pow_left]
      _ = ((pl.1 + pl.2.1 * 2 ^ 30 + pl.2.2.1 * 2 ^ 60 + pl.2.2.2 * 2 ^ 90) * 2 ^ rem) *
            LIMB_BASE64 ^ c0 := by rw [hshift_eq]
      _ = (f64Mant a * f64Mant b * 2 ^ rem) * LIMB_BASE64 ^ c0 := by rw [hprod_eq]
      _ = f64Mant a * f64Mant b * (LIMB_BASE64 ^ c0 * 2 ^ rem) := by
          rw [Nat.mul_assoc, Nat.mul_comm (2 ^ rem) (LIMB_BASE64 ^ c0)]
      _ = f64Mant a * f64Mant b * 2 ^ sh := by rw [hpow_sh]
  have hm0 : Int.ofNat dl.1 * Int.ofNat (LIMB_BASE64 ^ c0) = Int.ofNat (dl.1 * LIMB_BASE64 ^ c0) :=
    (Int.natCast_mul dl.1 (LIMB_BASE64 ^ c0)).symm
  have hm1 : Int.ofNat dl.2.1 * Int.ofNat (LIMB_BASE64 ^ (c0 + 1)) = Int.ofNat (dl.2.1 * LIMB_BASE64 ^ (c0 + 1)) :=
    (Int.natCast_mul dl.2.1 (LIMB_BASE64 ^ (c0 + 1))).symm
  have hm2 : Int.ofNat dl.2.2.1 * Int.ofNat (LIMB_BASE64 ^ (c0 + 2)) = Int.ofNat (dl.2.2.1 * LIMB_BASE64 ^ (c0 + 2)) :=
    (Int.natCast_mul dl.2.2.1 (LIMB_BASE64 ^ (c0 + 2))).symm
  have hm3 : Int.ofNat dl.2.2.2.1 * Int.ofNat (LIMB_BASE64 ^ (c0 + 3)) = Int.ofNat (dl.2.2.2.1 * LIMB_BASE64 ^ (c0 + 3)) :=
    (Int.natCast_mul dl.2.2.2.1 (LIMB_BASE64 ^ (c0 + 3))).symm
  have hm4 : Int.ofNat dl.2.2.2.2 * Int.ofNat (LIMB_BASE64 ^ (c0 + 4)) = Int.ofNat (dl.2.2.2.2 * LIMB_BASE64 ^ (c0 + 4)) :=
    (Int.natCast_mul dl.2.2.2.2 (LIMB_BASE64 ^ (c0 + 4))).symm
  have hint_eq :
      Int.ofNat dl.1 * Int.ofNat (LIMB_BASE64 ^ c0) +
      Int.ofNat dl.2.1 * Int.ofNat (LIMB_BASE64 ^ (c0 + 1)) +
      Int.ofNat dl.2.2.1 * Int.ofNat (LIMB_BASE64 ^ (c0 + 2)) +
      Int.ofNat dl.2.2.2.1 * Int.ofNat (LIMB_BASE64 ^ (c0 + 3)) +
      Int.ofNat dl.2.2.2.2 * Int.ofNat (LIMB_BASE64 ^ (c0 + 4)) =
      Int.ofNat (f64Mant a * f64Mant b * 2 ^ sh) := by
    rw [hm0, hm1, hm2, hm3, hm4]
    exact congrArg Int.ofNat hnat_eq
  calc s * Int.ofNat dl.1 * Int.ofNat (LIMB_BASE64 ^ c0) +
       (s * Int.ofNat dl.2.1 * Int.ofNat (LIMB_BASE64 ^ (c0 + 1)) +
        (s * Int.ofNat dl.2.2.1 * Int.ofNat (LIMB_BASE64 ^ (c0 + 2)) +
         (s * Int.ofNat dl.2.2.2.1 * Int.ofNat (LIMB_BASE64 ^ (c0 + 3)) +
          s * Int.ofNat dl.2.2.2.2 * Int.ofNat (LIMB_BASE64 ^ (c0 + 4)))))
      = s * (Int.ofNat dl.1 * Int.ofNat (LIMB_BASE64 ^ c0) +
             Int.ofNat dl.2.1 * Int.ofNat (LIMB_BASE64 ^ (c0 + 1)) +
             Int.ofNat dl.2.2.1 * Int.ofNat (LIMB_BASE64 ^ (c0 + 2)) +
             Int.ofNat dl.2.2.2.1 * Int.ofNat (LIMB_BASE64 ^ (c0 + 3)) +
             Int.ofNat dl.2.2.2.2 * Int.ofNat (LIMB_BASE64 ^ (c0 + 4))) := by
        simp only [Int.mul_add, Int.mul_assoc, Int.add_assoc]
    _ = s * Int.ofNat (f64Mant a * f64Mant b * 2 ^ sh) := by rw [hint_eq]

theorem kulisch144_no_i64_overflow_2p32 (n : Nat) (hn : n ≤ 2 ^ 32) :
    (Int.ofNat n) * (Int.ofNat (LIMB_BASE64 - 1)) < (2 ^ 63 : Int) :=
  kulisch72_no_i64_overflow_2p32 n hn

inductive F64DotTree where
  | leaf : FiniteF64 × FiniteF64 → F64DotTree
  | node : F64DotTree → F64DotTree → F64DotTree

def f64DotLeaves : F64DotTree → List (FiniteF64 × FiniteF64)
  | .leaf p => [p]
  | .node l r => f64DotLeaves l ++ f64DotLeaves r

def evalDotList144 : List (FiniteF64 × FiniteF64) → Kulisch144
  | [] => zero144
  | (a, b) :: xs => merge144 (f64DotTerm144 a b) (evalDotList144 xs)

def evalDotTree144 : F64DotTree → Kulisch144
  | .leaf (a, b) => f64DotTerm144 a b
  | .node l r => merge144 (evalDotTree144 l) (evalDotTree144 r)

theorem evalDotList144_append (xs ys : List (FiniteF64 × FiniteF64)) :
    evalDotList144 (xs ++ ys) = merge144 (evalDotList144 xs) (evalDotList144 ys) := by
  induction xs with
  | nil => simp [evalDotList144, kulisch144_merge_zero_left]
  | cons p rest ih =>
    rcases p with ⟨a, b⟩
    simp only [List.cons_append, evalDotList144]
    rw [ih, kulisch144_merge_assoc]

theorem evalDotTree144_eq_evalDotList144 (t : F64DotTree) :
    evalDotTree144 t = evalDotList144 (f64DotLeaves t) := by
  induction t with
  | leaf p =>
    rcases p with ⟨a, b⟩
    funext c
    simp [evalDotTree144, evalDotList144, f64DotLeaves, merge144, zero144, Int.add_zero]
  | node l r ihl ihr =>
    simp only [evalDotTree144, f64DotLeaves]
    rw [ihl, ihr, evalDotList144_append]

theorem evalDotList144_perm {xs ys : List (FiniteF64 × FiniteF64)} (h : xs.Perm ys) :
    evalDotList144 xs = evalDotList144 ys := by
  induction h with
  | nil => rfl
  | cons p _ ih =>
    rcases p with ⟨a, b⟩
    simp only [evalDotList144]
    rw [ih]
  | swap p q l =>
    rcases p with ⟨a1, b1⟩
    rcases q with ⟨a2, b2⟩
    simp only [evalDotList144]
    rw [← kulisch144_merge_assoc,
        kulisch144_merge_comm (f64DotTerm144 a2 b2) (f64DotTerm144 a1 b1),
        kulisch144_merge_assoc]
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

theorem kulisch144_dot_tree_invariance
    (t1 t2 : F64DotTree) (hperm : (f64DotLeaves t1).Perm (f64DotLeaves t2))
    (roundFn : Int → UInt64) :
    val144 (evalDotTree144 t1) = val144 (evalDotTree144 t2) ∧
    roundFn (val144 (evalDotTree144 t1)) = roundFn (val144 (evalDotTree144 t2)) := by
  have heq : evalDotTree144 t1 = evalDotTree144 t2 := by
    rw [evalDotTree144_eq_evalDotList144, evalDotTree144_eq_evalDotList144]
    exact evalDotList144_perm hperm
  exact ⟨congrArg val144 heq, congrArg (fun acc => roundFn (val144 acc)) heq⟩

/-! ## Pillar 3: Audited Syndrome TMR (`tmrVote64`, `tmrSyndrome64`, `tmrStatus64`) -/

def tmrVote64 (a b c : BitVec 64) : BitVec 64 :=
  bitVote64 a b c

def tmrSyndrome64 (a b c : BitVec 64) : BitVec 64 :=
  (a ^^^ b) ||| (a ^^^ c) ||| (b ^^^ c)

/-- Status codes: `0 = clean`, `1 = single_fault_masked`, `2 = multi_fault_detected`. -/
def tmrStatus64 (a b c : BitVec 64) : Nat :=
  if a == b && b == c then 0
  else if a == b || a == c || b == c then 1
  else 2

private theorem xor_zero_self64 (v : BitVec 64) : v ^^^ v = 0#64 := by
  ext i hi
  simp only [BitVec.getElem_xor, BitVec.getElem_zero]
  cases v[i] <;> rfl

private theorem xor_eq_left_iff_zero (v e : BitVec 64) : v ^^^ e = v ↔ e = 0#64 := by
  constructor
  · intro h
    ext i hi
    have hbit : (v ^^^ e)[i] = v[i] := (BitVec.eq_of_getElem_eq_iff.mp h) i hi
    simp only [BitVec.getElem_xor, BitVec.getElem_zero] at hbit ⊢
    cases hv : v[i] <;> cases he : e[i] <;> simp_all
  · intro h
    subst h
    ext i hi
    simp only [BitVec.getElem_xor, BitVec.getElem_zero]
    cases v[i] <;> rfl

private theorem xor_inj_left (v e1 e2 : BitVec 64) : v ^^^ e1 = v ^^^ e2 ↔ e1 = e2 := by
  constructor
  · intro h
    ext i hi
    have hbit : (v ^^^ e1)[i] = (v ^^^ e2)[i] := (BitVec.eq_of_getElem_eq_iff.mp h) i hi
    simp only [BitVec.getElem_xor] at hbit
    cases hv : v[i] <;> cases h1 : e1[i] <;> cases h2 : e2[i] <;> simp_all
  · intro h
    subst h
    rfl

private theorem or_xor_right_ne_zero {x y z : BitVec 64} (hx : x ≠ 0#64) :
    x ||| y ||| z ≠ 0#64 := by
  intro heq
  apply hx
  ext i hi
  have hbit : (x ||| y ||| z)[i] = (0#64 : BitVec 64)[i] :=
    (BitVec.eq_of_getElem_eq_iff.mp heq) i hi
  simp only [BitVec.getElem_or, BitVec.getElem_zero] at hbit ⊢
  cases hx0 : x[i] <;> cases hy0 : y[i] <;> cases hz0 : z[i] <;> simp_all

private theorem xor_cancel_left64 (v e : BitVec 64) : (v ^^^ e) ^^^ v = e := by
  ext i hi
  simp only [BitVec.getElem_xor]
  cases v[i] <;> cases e[i] <;> rfl

private theorem xor_cancel_right64 (v e : BitVec 64) : v ^^^ (v ^^^ e) = e := by
  ext i hi
  simp only [BitVec.getElem_xor]
  cases v[i] <;> cases e[i] <;> rfl

theorem tmr_clean_status_zero (v : BitVec 64) :
    tmrVote64 v v v = v ∧ tmrSyndrome64 v v v = 0#64 ∧ tmrStatus64 v v v = 0 := by
  refine ⟨(tmr_bitvote_masks_single_replica_burst v 0#64).1 |> fun h => by
      simpa [tmrVote64, (xor_eq_left_iff_zero v 0#64).mpr rfl] using h, ?_, ?_⟩
  · unfold tmrSyndrome64
    rw [xor_zero_self64 v]
    decide
  · unfold tmrStatus64
    simp

theorem tmr_single_fault_masked_and_flagged (v e : BitVec 64) (he : e ≠ 0#64) :
    (tmrVote64 (v ^^^ e) v v = v ∧
     tmrSyndrome64 (v ^^^ e) v v ≠ 0#64 ∧
     tmrStatus64 (v ^^^ e) v v = 1) ∧
    (tmrVote64 v (v ^^^ e) v = v ∧
     tmrSyndrome64 v (v ^^^ e) v ≠ 0#64 ∧
     tmrStatus64 v (v ^^^ e) v = 1) ∧
    (tmrVote64 v v (v ^^^ e) = v ∧
     tmrSyndrome64 v v (v ^^^ e) ≠ 0#64 ∧
     tmrStatus64 v v (v ^^^ e) = 1) := by
  have hm := tmr_bitvote_masks_single_replica_burst v e
  have hne : (v ^^^ e == v) = false := beq_false_of_ne (fun h => he ((xor_eq_left_iff_zero v e).mp h))
  have hne2 : (v == v ^^^ e) = false := beq_false_of_ne (fun h => he ((xor_eq_left_iff_zero v e).mp h.symm))
  have heq : (v == v) = true := by simp
  refine ⟨⟨hm.1, ?_, ?_⟩, ⟨hm.2.1, ?_, ?_⟩, ⟨hm.2.2, ?_, ?_⟩⟩
  · unfold tmrSyndrome64
    rw [xor_cancel_left64 v e]
    exact or_xor_right_ne_zero he
  · unfold tmrStatus64
    simp [hne]
  · unfold tmrSyndrome64
    rw [xor_cancel_right64 v e]
    exact or_xor_right_ne_zero he
  · unfold tmrStatus64
    simp [hne2]
  · unfold tmrSyndrome64
    rw [xor_zero_self64 v, xor_cancel_right64 v e]
    intro heqz
    apply he
    ext i hi
    have hbit : (0#64 ||| e ||| e)[i] = (0#64 : BitVec 64)[i] :=
      (BitVec.eq_of_getElem_eq_iff.mp heqz) i hi
    simp only [BitVec.getElem_or, BitVec.getElem_zero] at hbit ⊢
    cases he_i : e[i] <;> simp_all
  · unfold tmrStatus64
    simp [hne2]

theorem tmr_double_distinct_fault_detected_status_two
    (v e1 e2 : BitVec 64) (h1 : e1 ≠ 0#64) (h2 : e2 ≠ 0#64) (h12 : e1 ≠ e2) :
    (tmrStatus64 (v ^^^ e1) (v ^^^ e2) v = 2 ∧ tmrSyndrome64 (v ^^^ e1) (v ^^^ e2) v ≠ 0#64) ∧
    (tmrStatus64 (v ^^^ e1) v (v ^^^ e2) = 2 ∧ tmrSyndrome64 (v ^^^ e1) v (v ^^^ e2) ≠ 0#64) ∧
    (tmrStatus64 v (v ^^^ e1) (v ^^^ e2) = 2 ∧ tmrSyndrome64 v (v ^^^ e1) (v ^^^ e2) ≠ 0#64) := by
  have hne1 : (v ^^^ e1 == v) = false := beq_false_of_ne (fun h => h1 ((xor_eq_left_iff_zero v e1).mp h))
  have hne2 : (v ^^^ e2 == v) = false := beq_false_of_ne (fun h => h2 ((xor_eq_left_iff_zero v e2).mp h))
  have hne1r : (v == v ^^^ e1) = false := beq_false_of_ne (fun h => h1 ((xor_eq_left_iff_zero v e1).mp h.symm))
  have hne2r : (v == v ^^^ e2) = false := beq_false_of_ne (fun h => h2 ((xor_eq_left_iff_zero v e2).mp h.symm))
  have hne12 : (v ^^^ e1 == v ^^^ e2) = false := beq_false_of_ne (fun h => h12 ((xor_inj_left v e1 e2).mp h))
  have hs1 : ∀ a b c, tmrSyndrome64 a b c = 0#64 → a = c := by
    intro a b c heqz
    ext i hi
    have hbit : (tmrSyndrome64 a b c)[i] = (0#64 : BitVec 64)[i] :=
      (BitVec.eq_of_getElem_eq_iff.mp heqz) i hi
    simp only [tmrSyndrome64, BitVec.getElem_or, BitVec.getElem_xor, BitVec.getElem_zero] at hbit ⊢
    cases ha : a[i] <;> cases hb : b[i] <;> cases hc : c[i] <;> simp_all
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · unfold tmrStatus64; simp [hne12, hne1, hne2]
  · intro hz; exact h1 ((xor_eq_left_iff_zero v e1).mp (hs1 _ _ _ hz))
  · unfold tmrStatus64; simp [hne1, hne12, hne2r]
  · intro hz; exact h2 ((xor_eq_left_iff_zero v e2).mp (hs1 (v ^^^ e1) v (v ^^^ e2) hz |> fun _ => by
      ext i hi
      have hbit : (tmrSyndrome64 (v ^^^ e1) v (v ^^^ e2))[i] = (0#64 : BitVec 64)[i] :=
        (BitVec.eq_of_getElem_eq_iff.mp hz) i hi
      simp only [tmrSyndrome64, BitVec.getElem_or, BitVec.getElem_xor, BitVec.getElem_zero] at hbit ⊢
      cases hv : v[i] <;> cases h1i : e1[i] <;> cases h2i : e2[i] <;> simp_all))
  · unfold tmrStatus64; simp [hne1r, hne2r, hne12]
  · intro hz; exact h2 ((xor_eq_left_iff_zero v e2).mp (hs1 v (v ^^^ e1) (v ^^^ e2) hz).symm)

theorem tmr_double_colliding_fault_impossibility (v e : BitVec 64) (he : e ≠ 0#64) :
    tmrVote64 (v ^^^ e) (v ^^^ e) v = v ^^^ e ∧ v ^^^ e ≠ v := by
  refine ⟨?_, fun h => he ((xor_eq_left_iff_zero v e).mp h)⟩
  ext i hi
  simp only [tmrVote64, bitVote64, BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_xor]
  cases v[i] <;> cases e[i] <;> rfl

end Sounio.SCZeroAxiomDotSyndrome
