import Init.Data.List.Perm
import SCTriadIntegrity
import SCZeroAxiomDotSyndrome

/-!
  SCEpistemicSiliconTriad.lean — ADR-049 Core CI Mechanization (`0` axioms, `0` sorry, `0` native_decide)

  Unifies three formal pillars across language, compiler, GPU, and physical FPGA silicon:
    Pillar I-A (Radix-`2^32` Wire-Slice Isomorphism & `Kulisch136` 4,352-bit Completeness):
      1. `twos_comp_floor_div_pow32` & `twos_comp_mod_pow32_bounds`: `>> 32` & low-32 mask replace `/` and `%`.
      2. `mantissa53_mul_split32_exact`: Exact 4-multiply `32×32->64` significand product decomposition.
      3. `shifted_prod_fits_5_limbs_and_136_span`: 5 radix-`2^32` limbs, index `≤ 131 < 136`, zero `i64` overflow.
      4. `five_consecutive_mod8_pairwise_distinct`: Conflict-free 8-way cyclic LUTRAM banking.
      5. `quad_phase_fold_eq_total` & `quad_phase_rec_mii_one`: 4-phase folding collapses RecMII to `1`.

    Pillar I-B (Unified 3-Lane `Kulisch136` TMR + Epistemic Syndrome → `Knowledge<f64>`):
      6. `kulisch136_clean_iff_status_zero`
      7. `kulisch136_single_lane_burst_recovers_exact`
      8. `kulisch136_same_limb_double_fault_refused` & `kulisch136_cross_limb_two_lane_fault_refused`
      9. `epistemic_knowledge_lift_sound`

    Pillar II (`O(1)` Reversible Counterfactual `Kulisch136` Group Across 600 Orders of Magnitude):
     10. `kulisch136_unadd_left_inv` & `kulisch136_add_right_inv`
     11. `kulisch136_600_orders_subnormal_counterfactual`

    Pillar III (Per-Compilation Zero-Axiom Translation Certificate Schema):
     12. `translation_cert_obligations_sound`
-/

namespace Sounio.SCEpistemicSiliconTriad

open Sounio.SCTriadIntegrity

/-! ## Pillar I-A: Radix-`2^32` Wire-Slice Isomorphism & `Kulisch136` Completeness -/

def RADIX32_BITS : Nat := 32
def LIMB_BASE32 : Nat := 2 ^ RADIX32_BITS
def LIMB_COUNT_R32 : Nat := 136
def BANK_COUNT_8 : Nat := 8
def PHASE_COUNT_4 : Nat := 4

abbrev Kulisch136 := Fin LIMB_COUNT_R32 → Int

def zero136 : Kulisch136 := fun _ => 0

def merge136 (a b : Kulisch136) : Kulisch136 := fun c => a c + b c

def unadd136 (a b : Kulisch136) : Kulisch136 := fun c => a c - b c

def unitLimb136 (idx : Nat) (v : Int) : Kulisch136 :=
  fun c => if c.val = idx then v else 0

def limbWeight136 (c : Fin LIMB_COUNT_R32) : Int :=
  Int.ofNat (LIMB_BASE32 ^ c.val)

def val136 (a : Kulisch136) : Int :=
  listSumInt ((List.finRange LIMB_COUNT_R32).map fun c => a c * limbWeight136 c)

theorem twos_comp_floor_div_pow32 (s : Int) :
    s = (s / (2 ^ 32 : Int)) * (2 ^ 32 : Int) + (s % (2 ^ 32 : Int)) ∧
    (s - s % (2 ^ 32 : Int)) / (2 ^ 32 : Int) = s / (2 ^ 32 : Int) := by
  omega

theorem twos_comp_mod_pow32_bounds (s : Int) :
    (0 : Int) ≤ s % (2 ^ 32 : Int) ∧ s % (2 ^ 32 : Int) < (2 ^ 32 : Int) := by
  omega

theorem mantissa53_mul_split32_exact (ma mb : Nat) (ha : ma < 2 ^ 53) (hb : mb < 2 ^ 53) :
    let a0 := ma % 2 ^ 32
    let a1 := ma / 2 ^ 32
    let b0 := mb % 2 ^ 32
    let b1 := mb / 2 ^ 32
    a0 < 2 ^ 32 ∧ a1 < 2 ^ 21 ∧ b0 < 2 ^ 32 ∧ b1 < 2 ^ 21 ∧
    (a0 + a1 * 2 ^ 32) * (b0 + b1 * 2 ^ 32) = ma * mb ∧
    ma * mb < 2 ^ 106 := by
  dsimp only
  have ha_eq : ma % 2 ^ 32 + (ma / 2 ^ 32) * 2 ^ 32 = ma := by omega
  have hb_eq : mb % 2 ^ 32 + (mb / 2 ^ 32) * 2 ^ 32 = mb := by omega
  have ha0 : ma % 2 ^ 32 < 2 ^ 32 := by omega
  have ha1 : ma / 2 ^ 32 < 2 ^ 21 := by omega
  have hb0 : mb % 2 ^ 32 < 2 ^ 32 := by omega
  have hb1 : mb / 2 ^ 32 < 2 ^ 21 := by omega
  have hprod : ma * mb < 2 ^ 106 := by
    have hlt := Nat.mul_lt_mul_of_lt_of_lt ha hb
    have h106 : 2 ^ 53 * 2 ^ 53 = 2 ^ 106 := by decide
    omega
  refine ⟨ha0, ha1, hb0, hb1, ?_, hprod⟩
  rw [ha_eq, hb_eq]

private theorem nat_mul_lt_pow_bound {p k B K : Nat} (hp : p < B) (hk : k ≤ K) :
    p * k < B * (K + 1) := by
  have hk_lt : k < K + 1 := Nat.lt_succ_of_le hk
  exact Nat.mul_lt_mul_of_lt_of_lt hp hk_lt

theorem shifted_prod_fits_5_limbs_and_136_span
    (p r sh N : Nat) (hp : p < 2 ^ 106) (hr : r < 32) (hsh : sh ≤ 4090) (hN : N ≤ 2 ^ 31 - 1) :
    p * 2 ^ r < 2 ^ 137 ∧
    2 ^ 137 < 2 ^ (5 * 32) ∧
    (sh / 32) + 4 ≤ 131 ∧
    (sh / 32) + 4 < LIMB_COUNT_R32 ∧
    (Int.ofNat N) * (Int.ofNat (2 ^ 32 - 1)) < (2 ^ 63 - 1 : Int) := by
  have h2r : 2 ^ r ≤ 2 ^ 31 := Nat.pow_le_pow_right (by omega) (by omega)
  have hmul : p * 2 ^ r < 2 ^ 106 * 2 ^ 31 := by
    calc p * 2 ^ r ≤ p * 2 ^ 31 := Nat.mul_le_mul_left p h2r
      _ < 2 ^ 106 * 2 ^ 31 := Nat.mul_lt_mul_of_pos_right hp (by decide)
  have h137 : 2 ^ 106 * 2 ^ 31 = 2 ^ 137 := by decide
  have h160 : 2 ^ 137 < 2 ^ (5 * 32) := by decide
  have hlimb : (sh / 32) + 4 ≤ 131 ∧ (sh / 32) + 4 < LIMB_COUNT_R32 := by
    unfold LIMB_COUNT_R32
    omega
  have hovf : (Int.ofNat N) * (Int.ofNat (2 ^ 32 - 1)) < (2 ^ 63 - 1 : Int) := by
    have h1 : (Int.ofNat N) ≤ ((2 ^ 31 - 1 : Nat) : Int) := Int.ofNat_le.mpr hN
    have hmul_le : (Int.ofNat N) * (Int.ofNat (2 ^ 32 - 1)) ≤
        ((2 ^ 31 - 1 : Nat) : Int) * (Int.ofNat (2 ^ 32 - 1)) :=
      Int.mul_le_mul_of_nonneg_right h1 (by decide)
    have hbound : ((2 ^ 31 - 1 : Nat) : Int) * (Int.ofNat (2 ^ 32 - 1)) < (2 ^ 63 - 1 : Int) := by decide
    omega
  exact ⟨by omega, h160, hlimb.1, hlimb.2, hovf⟩

theorem five_consecutive_mod8_pairwise_distinct
    (c0 j k : Nat) (hj : j < 5) (hk : k < 5) (hne : j ≠ k) :
    (c0 + j) % 8 ≠ (c0 + k) % 8 := by
  omega

def foldQuadPhase (ph0 ph1 ph2 ph3 : Kulisch136) : Kulisch136 :=
  fun c => ph0 c + ph1 c + ph2 c + ph3 c

theorem val136_merge_hom (a b : Kulisch136) :
    val136 (merge136 a b) = val136 a + val136 b := by
  unfold val136 merge136
  have heq :
      ((List.finRange LIMB_COUNT_R32).map fun c => (a c + b c) * limbWeight136 c) =
      ((List.finRange LIMB_COUNT_R32).map fun c => a c * limbWeight136 c + b c * limbWeight136 c) := by
    refine List.map_congr_left ?_
    intro c _
    exact Int.add_mul (a c) (b c) (limbWeight136 c)
  rw [heq, listSumInt_map_add]

theorem quad_phase_fold_eq_total (ph0 ph1 ph2 ph3 : Kulisch136) :
    foldQuadPhase ph0 ph1 ph2 ph3 = merge136 (merge136 (merge136 ph0 ph1) ph2) ph3 ∧
    val136 (foldQuadPhase ph0 ph1 ph2 ph3) =
      val136 ph0 + val136 ph1 + val136 ph2 + val136 ph3 := by
  have hdef : foldQuadPhase ph0 ph1 ph2 ph3 = merge136 (merge136 (merge136 ph0 ph1) ph2) ph3 := by
    rfl
  refine ⟨hdef, ?_⟩
  rw [hdef, val136_merge_hom, val136_merge_hom, val136_merge_hom]

theorem quad_phase_rec_mii_one (lat : Nat) (hlat : lat ≤ 4) :
    (lat + 3) / 4 ≤ 1 := by
  omega

/-! ## Pillar I-B: Unified 3-Lane `Kulisch136` TMR + Epistemic Syndrome → `Knowledge<f64>` -/

def tmrVoteLimb (a b c : Int) : Int :=
  if a = b then a else if a = c then a else b

def tmrVote136 (L0 L1 L2 : Kulisch136) : Kulisch136 :=
  fun c => tmrVoteLimb (L0 c) (L1 c) (L2 c)

abbrev Mask3 := Bool × Bool × Bool

def mask3Or (x y : Mask3) : Mask3 :=
  (x.1 || y.1, x.2.1 || y.2.1, x.2.2 || y.2.2)

def mask3ToNat (m : Mask3) : Nat :=
  (if m.1 then 1 else 0) + (if m.2.1 then 2 else 0) + (if m.2.2 then 4 else 0)

def laneMask3At (a b c : Int) : Mask3 :=
  if a = b ∧ b = c then (false, false, false)
  else if b = c then (true, false, false)
  else if a = c then (false, true, false)
  else if a = b then (false, false, true)
  else (true, true, true)

def laneMaskAt (a b c : Int) : Nat :=
  mask3ToNat (laneMask3At a b c)

def foldOrMask3 (acc : Mask3) : List Mask3 → Mask3
  | [] => acc
  | x :: xs => foldOrMask3 (mask3Or acc x) xs

def countNonZero3 : List Mask3 → Nat
  | [] => 0
  | x :: xs => (if x = (false, false, false) then 0 else 1) + countNonZero3 xs

def faultedMask3_136 (L0 L1 L2 : Kulisch136) : Mask3 :=
  foldOrMask3 (false, false, false)
    ((List.finRange LIMB_COUNT_R32).map fun c => laneMask3At (L0 c) (L1 c) (L2 c))

def faultedLaneMask136 (L0 L1 L2 : Kulisch136) : Nat :=
  mask3ToNat (faultedMask3_136 L0 L1 L2)

def disagreeCount136 (L0 L1 L2 : Kulisch136) : Nat :=
  countNonZero3 ((List.finRange LIMB_COUNT_R32).map fun c => laneMask3At (L0 c) (L1 c) (L2 c))

/-- `0 = clean`, `1 = single_lane_burst_masked`, `2 = multi_lane_or_colliding_refused`. -/
def tmrStatus136 (L0 L1 L2 : Kulisch136) : Nat :=
  let m := faultedLaneMask136 L0 L1 L2
  if m = 0 then 0
  else if m = 1 ∨ m = 2 ∨ m = 4 then 1
  else 2

def tmrSyndrome136 (L0 L1 L2 : Kulisch136) : Nat :=
  let s := tmrStatus136 L0 L1 L2
  if s = 0 then 0
  else s * 256 + faultedLaneMask136 L0 L1 L2 * 16 + disagreeCount136 L0 L1 L2

private theorem mask3ToNat_eq_zero_iff (m : Mask3) :
    mask3ToNat m = 0 ↔ m = (false, false, false) := by
  rcases m with ⟨b0, b1, b2⟩
  cases b0 <;> cases b1 <;> cases b2 <;> simp [mask3ToNat]

private theorem foldOrMask3_fst_pres (xs : List Mask3) (acc : Mask3) :
    acc.1 = true → (foldOrMask3 acc xs).1 = true := by
  induction xs generalizing acc with
  | nil => intro h; exact h
  | cons x xr ih =>
    intro h
    apply ih
    simp [mask3Or, h]

private theorem foldOrMask3_snd_pres (xs : List Mask3) (acc : Mask3) :
    acc.2.1 = true → (foldOrMask3 acc xs).2.1 = true := by
  induction xs generalizing acc with
  | nil => intro h; exact h
  | cons x xr ih =>
    intro h
    apply ih
    simp [mask3Or, h]

private theorem foldOrMask3_thd_pres (xs : List Mask3) (acc : Mask3) :
    acc.2.2 = true → (foldOrMask3 acc xs).2.2 = true := by
  induction xs generalizing acc with
  | nil => intro h; exact h
  | cons x xr ih =>
    intro h
    apply ih
    simp [mask3Or, h]

private theorem foldOrMask3_fst_sets (xs : List Mask3) (acc : Mask3)
    (hex : ∃ x ∈ xs, x.1 = true) : (foldOrMask3 acc xs).1 = true := by
  induction xs generalizing acc with
  | nil => rcases hex with ⟨_, h, _⟩; cases h
  | cons y yr ih =>
    rcases hex with ⟨x, hx, hx1⟩
    rcases List.mem_cons.mp hx with rfl | hxr
    · exact foldOrMask3_fst_pres yr (mask3Or acc x) (by simp [mask3Or, hx1])
    · exact ih (mask3Or acc y) ⟨x, hxr, hx1⟩

private theorem foldOrMask3_snd_sets (xs : List Mask3) (acc : Mask3)
    (hex : ∃ x ∈ xs, x.2.1 = true) : (foldOrMask3 acc xs).2.1 = true := by
  induction xs generalizing acc with
  | nil => rcases hex with ⟨_, h, _⟩; cases h
  | cons y yr ih =>
    rcases hex with ⟨x, hx, hx2⟩
    rcases List.mem_cons.mp hx with rfl | hxr
    · exact foldOrMask3_snd_pres yr (mask3Or acc x) (by simp [mask3Or, hx2])
    · exact ih (mask3Or acc y) ⟨x, hxr, hx2⟩

private theorem foldOrMask3_thd_sets (xs : List Mask3) (acc : Mask3)
    (hex : ∃ x ∈ xs, x.2.2 = true) : (foldOrMask3 acc xs).2.2 = true := by
  induction xs generalizing acc with
  | nil => rcases hex with ⟨_, h, _⟩; cases h
  | cons y yr ih =>
    rcases hex with ⟨x, hx, hx3⟩
    rcases List.mem_cons.mp hx with rfl | hxr
    · exact foldOrMask3_thd_pres yr (mask3Or acc x) (by simp [mask3Or, hx3])
    · exact ih (mask3Or acc y) ⟨x, hxr, hx3⟩

private theorem foldOrMask3_eq_false_all (xs : List Mask3) (acc : Mask3) :
    foldOrMask3 acc xs = (false, false, false) →
    acc = (false, false, false) ∧ ∀ x ∈ xs, x = (false, false, false) := by
  induction xs generalizing acc with
  | nil =>
    intro h
    exact ⟨h, fun _ hm => by cases hm⟩
  | cons y yr ih =>
    intro h
    have ⟨hacc, hyr⟩ := ih (mask3Or acc y) h
    have ⟨ha, hy⟩ : acc = (false, false, false) ∧ y = (false, false, false) := by
      rcases acc with ⟨a0, a1, a2⟩
      rcases y with ⟨y0, y1, y2⟩
      cases a0 <;> cases a1 <;> cases a2 <;> cases y0 <;> cases y1 <;> cases y2 <;>
        simp [mask3Or] at hacc <;> exact ⟨rfl, rfl⟩
    refine ⟨ha, ?_⟩
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hmem
    · exact hy
    · exact hyr x hmem

private theorem foldOrMask3_all_false (xs : List Mask3) (acc : Mask3)
    (hacc : acc = (false, false, false)) (hxs : ∀ x ∈ xs, x = (false, false, false)) :
    foldOrMask3 acc xs = (false, false, false) := by
  subst hacc
  induction xs with
  | nil => rfl
  | cons y yr ih =>
    have hy : y = (false, false, false) := hxs y (by simp)
    have hyr : ∀ x ∈ yr, x = (false, false, false) := fun x hx => hxs x (by simp [hx])
    simp only [foldOrMask3, hy, mask3Or, Bool.false_or]
    exact ih hyr

private theorem mask3Or_self (m : Mask3) : mask3Or m m = m := by
  rcases m with ⟨b0, b1, b2⟩
  cases b0 <;> cases b1 <;> cases b2 <;> rfl

private theorem mask3Or_false_right (m : Mask3) : mask3Or m (false, false, false) = m := by
  rcases m with ⟨b0, b1, b2⟩
  cases b0 <;> cases b1 <;> cases b2 <;> rfl

private theorem mask3Or_false_left (m : Mask3) : mask3Or (false, false, false) m = m := by
  rcases m with ⟨b0, b1, b2⟩
  cases b0 <;> cases b1 <;> cases b2 <;> rfl

private theorem foldOrMask3_mem_zero_or (tgt : Mask3) (xs : List Mask3) (acc : Mask3)
    (hacc : acc = (false, false, false) ∨ acc = tgt)
    (hxs : ∀ x ∈ xs, x = (false, false, false) ∨ x = tgt) :
    foldOrMask3 acc xs = (false, false, false) ∨ foldOrMask3 acc xs = tgt := by
  induction xs generalizing acc with
  | nil => exact hacc
  | cons y yr ih =>
    have hy := hxs y (by simp)
    have hyr : ∀ x ∈ yr, x = (false, false, false) ∨ x = tgt := fun x hx => hxs x (by simp [hx])
    apply ih
    · rcases hacc with rfl | h_a <;> rcases hy with rfl | h_y
      · left; rfl
      · right; rw [h_y]; exact mask3Or_false_left tgt
      · right; rw [h_a]; exact mask3Or_false_right tgt
      · right; rw [h_a, h_y]; exact mask3Or_self tgt
    · exact hyr

private theorem status_of_mask3_zero :
    (if mask3ToNat (false, false, false) = 0 then 0
     else if mask3ToNat (false, false, false) = 1 ∨ mask3ToNat (false, false, false) = 2 ∨ mask3ToNat (false, false, false) = 4 then 1
     else 2) = 0 := rfl

private theorem status_of_mask3_one (n : Nat) (h : n = 1 ∨ n = 2 ∨ n = 4) :
    (if n = 0 then 0 else if n = 1 ∨ n = 2 ∨ n = 4 then 1 else 2) = 1 := by
  rcases h with rfl | rfl | rfl <;> rfl

private theorem syndrome_of_status_one (m dc : Nat) (hm : m = 1 ∨ m = 2 ∨ m = 4) :
    (let s := if m = 0 then 0 else if m = 1 ∨ m = 2 ∨ m = 4 then 1 else 2;
     if s = 0 then 0 else s * 256 + m * 16 + dc) ≠ 0 := by
  rcases hm with rfl | rfl | rfl <;> simp

private theorem status_of_mask3_two (m : Mask3) (h0 : m.1 = true) (h1 : m.2.1 = true) :
    (let k := mask3ToNat m; if k = 0 then 0 else if k = 1 ∨ k = 2 ∨ k = 4 then 1 else 2) = 2 := by
  rcases m with ⟨a, b, c⟩
  dsimp only at h0 h1
  subst h0; subst h1
  cases c <;> simp [mask3ToNat]

private theorem status_of_mask3_eq_zero (m : Mask3)
    (h : (let k := mask3ToNat m; if k = 0 then 0 else if k = 1 ∨ k = 2 ∨ k = 4 then 1 else 2) = 0) :
    mask3ToNat m = 0 := by
  dsimp only at h
  split at h
  · assumption
  · split at h <;> omega

theorem kulisch136_clean_iff_status_zero (L0 L1 L2 : Kulisch136) :
    tmrStatus136 L0 L1 L2 = 0 ↔ (∀ c : Fin LIMB_COUNT_R32, L0 c = L1 c ∧ L1 c = L2 c) := by
  unfold tmrStatus136 faultedLaneMask136
  constructor
  · intro hst c
    have hm0 : mask3ToNat (faultedMask3_136 L0 L1 L2) = 0 := status_of_mask3_eq_zero _ hst
    have hf : faultedMask3_136 L0 L1 L2 = (false, false, false) :=
      (mask3ToNat_eq_zero_iff _).mp hm0
    have ⟨_, hall⟩ := foldOrMask3_eq_false_all _ _ hf
    have hmc := hall (laneMask3At (L0 c) (L1 c) (L2 c))
      (List.mem_map.mpr ⟨c, List.mem_finRange c, rfl⟩)
    unfold laneMask3At at hmc
    split at hmc
    · assumption
    · split at hmc
      · cases hmc
      · split at hmc
        · cases hmc
        · split at hmc <;> cases hmc
  · intro hall
    have hf : faultedMask3_136 L0 L1 L2 = (false, false, false) := by
      apply foldOrMask3_all_false _ _ rfl
      intro x hx
      rcases List.mem_map.mp hx with ⟨c, _, rfl⟩
      have h := hall c
      unfold laneMask3At
      simp [h.1, h.2]
    dsimp only
    rw [hf]
    exact status_of_mask3_zero

theorem kulisch136_single_lane_burst_recovers_exact
    (T B : Kulisch136) (c0 : Fin LIMB_COUNT_R32) (hdiff : B c0 ≠ T c0) :
    ((∀ c, tmrVote136 B T T c = T c) ∧ tmrStatus136 B T T = 1 ∧ tmrSyndrome136 B T T ≠ 0) ∧
    ((∀ c, tmrVote136 T B T c = T c) ∧ tmrStatus136 T B T = 1 ∧ tmrSyndrome136 T B T ≠ 0) ∧
    ((∀ c, tmrVote136 T T B c = T c) ∧ tmrStatus136 T T B = 1 ∧ tmrSyndrome136 T T B ≠ 0) := by
  have hm0 : faultedMask3_136 B T T = (true, false, false) := by
    have hmem := foldOrMask3_mem_zero_or (true, false, false)
      ((List.finRange LIMB_COUNT_R32).map fun c => laneMask3At (B c) (T c) (T c))
      (false, false, false) (Or.inl rfl)
      (fun x hx => by
        rcases List.mem_map.mp hx with ⟨c, _, rfl⟩
        unfold laneMask3At
        by_cases hc : B c = T c
        · left; simp [hc]
        · right; simp [hc])
    have hf1 : (faultedMask3_136 B T T).1 = true := by
      apply foldOrMask3_fst_sets
      refine ⟨laneMask3At (B c0) (T c0) (T c0), List.mem_map.mpr ⟨c0, List.mem_finRange c0, rfl⟩, ?_⟩
      unfold laneMask3At; simp [hdiff]
    rcases hmem with hzero | hok
    · unfold faultedMask3_136 at hf1; rw [hzero] at hf1; cases hf1
    · exact hok
  have hm1 : faultedMask3_136 T B T = (false, true, false) := by
    have hmem := foldOrMask3_mem_zero_or (false, true, false)
      ((List.finRange LIMB_COUNT_R32).map fun c => laneMask3At (T c) (B c) (T c))
      (false, false, false) (Or.inl rfl)
      (fun x hx => by
        rcases List.mem_map.mp hx with ⟨c, _, rfl⟩
        unfold laneMask3At
        by_cases hc : T c = B c
        · left; simp [hc]
        · right; have hc' : B c ≠ T c := fun h => hc h.symm; simp [hc, hc'])
    have hf2 : (faultedMask3_136 T B T).2.1 = true := by
      apply foldOrMask3_snd_sets
      refine ⟨laneMask3At (T c0) (B c0) (T c0), List.mem_map.mpr ⟨c0, List.mem_finRange c0, rfl⟩, ?_⟩
      unfold laneMask3At
      have hc : T c0 ≠ B c0 := fun h => hdiff h.symm
      simp [hc, hdiff]
    rcases hmem with hzero | hok
    · unfold faultedMask3_136 at hf2; rw [hzero] at hf2; cases hf2
    · exact hok
  have hm2 : faultedMask3_136 T T B = (false, false, true) := by
    have hmem := foldOrMask3_mem_zero_or (false, false, true)
      ((List.finRange LIMB_COUNT_R32).map fun c => laneMask3At (T c) (T c) (B c))
      (false, false, false) (Or.inl rfl)
      (fun x hx => by
        rcases List.mem_map.mp hx with ⟨c, _, rfl⟩
        unfold laneMask3At
        by_cases hc : T c = B c
        · left; simp [hc]
        · right; simp [hc])
    have hf3 : (faultedMask3_136 T T B).2.2 = true := by
      apply foldOrMask3_thd_sets
      refine ⟨laneMask3At (T c0) (T c0) (B c0), List.mem_map.mpr ⟨c0, List.mem_finRange c0, rfl⟩, ?_⟩
      unfold laneMask3At
      have hc : T c0 ≠ B c0 := fun h => hdiff h.symm
      simp [hc]
    rcases hmem with hzero | hok
    · unfold faultedMask3_136 at hf3; rw [hzero] at hf3; cases hf3
    · exact hok
  have hfn0 : faultedLaneMask136 B T T = 1 := by unfold faultedLaneMask136; rw [hm0]; rfl
  have hfn1 : faultedLaneMask136 T B T = 2 := by unfold faultedLaneMask136; rw [hm1]; rfl
  have hfn2 : faultedLaneMask136 T T B = 4 := by unfold faultedLaneMask136; rw [hm2]; rfl
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩⟩
  · intro c; unfold tmrVote136 tmrVoteLimb; by_cases hc : B c = T c <;> simp [hc]
  · unfold tmrStatus136; dsimp only; rw [hfn0]; exact status_of_mask3_one 1 (Or.inl rfl)
  · unfold tmrSyndrome136 tmrStatus136; dsimp only; rw [hfn0]; exact syndrome_of_status_one 1 _ (Or.inl rfl)
  · intro c; unfold tmrVote136 tmrVoteLimb; by_cases hc : T c = B c <;> simp [hc]
  · unfold tmrStatus136; dsimp only; rw [hfn1]; exact status_of_mask3_one 2 (Or.inr (Or.inl rfl))
  · unfold tmrSyndrome136 tmrStatus136; dsimp only; rw [hfn1]; exact syndrome_of_status_one 2 _ (Or.inr (Or.inl rfl))
  · intro c; unfold tmrVote136 tmrVoteLimb; simp
  · unfold tmrStatus136; dsimp only; rw [hfn2]; exact status_of_mask3_one 4 (Or.inr (Or.inr rfl))
  · unfold tmrSyndrome136 tmrStatus136; dsimp only; rw [hfn2]; exact syndrome_of_status_one 4 _ (Or.inr (Or.inr rfl))

theorem kulisch136_same_limb_double_fault_refused
    (L0 L1 L2 : Kulisch136) (c0 : Fin LIMB_COUNT_R32)
    (h01 : L0 c0 ≠ L1 c0) (h02 : L0 c0 ≠ L2 c0) (h12 : L1 c0 ≠ L2 c0) :
    tmrStatus136 L0 L1 L2 = 2 := by
  have hc_mem : laneMask3At (L0 c0) (L1 c0) (L2 c0) ∈
      (List.finRange LIMB_COUNT_R32).map fun k => laneMask3At (L0 k) (L1 k) (L2 k) :=
    List.mem_map.mpr ⟨c0, List.mem_finRange c0, rfl⟩
  have hval : laneMask3At (L0 c0) (L1 c0) (L2 c0) = (true, true, true) := by
    unfold laneMask3At
    simp [h01, h02, h12]
  have hp0 : (laneMask3At (L0 c0) (L1 c0) (L2 c0)).1 = true := by rw [hval]
  have hp1 : (laneMask3At (L0 c0) (L1 c0) (L2 c0)).2.1 = true := by rw [hval]
  have hb0 : (faultedMask3_136 L0 L1 L2).1 = true :=
    foldOrMask3_fst_sets _ (false, false, false) ⟨_, hc_mem, hp0⟩
  have hb1 : (faultedMask3_136 L0 L1 L2).2.1 = true :=
    foldOrMask3_snd_sets _ (false, false, false) ⟨_, hc_mem, hp1⟩
  unfold tmrStatus136 faultedLaneMask136
  exact status_of_mask3_two (faultedMask3_136 L0 L1 L2) hb0 hb1

theorem kulisch136_cross_limb_two_lane_fault_refused
    (L0 L1 L2 : Kulisch136) (c1 c2 : Fin LIMB_COUNT_R32)
    (h1 : L0 c1 ≠ L1 c1 ∧ L1 c1 = L2 c1)
    (h2 : L1 c2 ≠ L0 c2 ∧ L0 c2 = L2 c2) :
    tmrStatus136 L0 L1 L2 = 2 := by
  have hm1_mem : laneMask3At (L0 c1) (L1 c1) (L2 c1) ∈
      (List.finRange LIMB_COUNT_R32).map fun k => laneMask3At (L0 k) (L1 k) (L2 k) :=
    List.mem_map.mpr ⟨c1, List.mem_finRange c1, rfl⟩
  have hm2_mem : laneMask3At (L0 c2) (L1 c2) (L2 c2) ∈
      (List.finRange LIMB_COUNT_R32).map fun k => laneMask3At (L0 k) (L1 k) (L2 k) :=
    List.mem_map.mpr ⟨c2, List.mem_finRange c2, rfl⟩
  have hv1 : laneMask3At (L0 c1) (L1 c1) (L2 c1) = (true, false, false) := by
    have h02 : L0 c1 ≠ L2 c1 := by rw [← h1.2]; exact h1.1
    unfold laneMask3At; simp [h1.2, h02]
  have hv2 : laneMask3At (L0 c2) (L1 c2) (L2 c2) = (false, true, false) := by
    have h12 : L1 c2 ≠ L2 c2 := by rw [← h2.2]; exact h2.1
    unfold laneMask3At; simp [h12, h2.2]
  have hp0 : (laneMask3At (L0 c1) (L1 c1) (L2 c1)).1 = true := by rw [hv1]
  have hp1 : (laneMask3At (L0 c2) (L1 c2) (L2 c2)).2.1 = true := by rw [hv2]
  have hb0 : (faultedMask3_136 L0 L1 L2).1 = true :=
    foldOrMask3_fst_sets _ (false, false, false) ⟨_, hm1_mem, hp0⟩
  have hb1 : (faultedMask3_136 L0 L1 L2).2.1 = true :=
    foldOrMask3_snd_sets _ (false, false, false) ⟨_, hm2_mem, hp1⟩
  unfold tmrStatus136 faultedLaneMask136
  exact status_of_mask3_two (faultedMask3_136 L0 L1 L2) hb0 hb1

inductive SiliconProvenance where
  | cleanSilicon
  | degradedSEU (syndrome : Nat)
  | splitBrainRefused (syndrome : Nat)
  deriving DecidableEq, Repr

structure EpistemicKnowledge where
  accepted : Bool
  value : Kulisch136
  syndrome : Nat
  provenance : SiliconProvenance

def siliconLiftKnowledge (L0 L1 L2 : Kulisch136) : EpistemicKnowledge :=
  let st := tmrStatus136 L0 L1 L2
  let syn := tmrSyndrome136 L0 L1 L2
  if st = 0 then
    { accepted := true, value := tmrVote136 L0 L1 L2, syndrome := syn, provenance := .cleanSilicon }
  else if st = 1 then
    { accepted := true, value := tmrVote136 L0 L1 L2, syndrome := syn, provenance := .degradedSEU syn }
  else
    { accepted := false, value := zero136, syndrome := syn, provenance := .splitBrainRefused syn }

theorem epistemic_knowledge_lift_sound (L0 L1 L2 : Kulisch136) :
    let ek := siliconLiftKnowledge L0 L1 L2
    (tmrStatus136 L0 L1 L2 = 0 → ek.accepted = true ∧ ek.syndrome = 0 ∧ ek.provenance = .cleanSilicon) ∧
    (tmrStatus136 L0 L1 L2 = 1 → ek.accepted = true ∧ ek.syndrome ≠ 0 ∧ ek.provenance = .degradedSEU ek.syndrome) ∧
    (tmrStatus136 L0 L1 L2 = 2 → ek.accepted = false ∧ ek.syndrome ≠ 0 ∧ ek.provenance = .splitBrainRefused ek.syndrome) := by
  dsimp only [siliconLiftKnowledge]
  refine ⟨?_, ?_, ?_⟩
  · intro h0
    have hsyn : tmrSyndrome136 L0 L1 L2 = 0 := by unfold tmrSyndrome136; simp [h0]
    simp [h0, hsyn]
  · intro h1
    have hsyn : tmrSyndrome136 L0 L1 L2 ≠ 0 := by
      unfold tmrSyndrome136; simp [h1]
    simp [h1, hsyn]
  · intro h2
    have hsyn : tmrSyndrome136 L0 L1 L2 ≠ 0 := by
      unfold tmrSyndrome136; simp [h2]
    simp [h2, hsyn]

/-! ## Pillar II: `O(1)` Reversible Counterfactual `Kulisch136` Across 600 Orders of Magnitude -/

theorem kulisch136_unadd_left_inv (acc term : Kulisch136) :
    unadd136 (merge136 acc term) term = acc := by
  funext c
  unfold unadd136 merge136
  omega

theorem kulisch136_add_right_inv (acc term : Kulisch136) :
    merge136 (unadd136 acc term) term = acc := by
  funext c
  unfold merge136 unadd136
  omega

theorem val136_zero : val136 zero136 = 0 := by
  unfold val136 zero136
  have hzero : ((List.finRange LIMB_COUNT_R32).map fun c => (0 : Int) * limbWeight136 c) =
      (List.finRange LIMB_COUNT_R32).map (fun _ => (0 : Int)) := by
    refine List.map_congr_left ?_
    intro c _
    exact Int.zero_mul _
  rw [hzero, listSumInt_map_zero]

theorem val136_unitLimb {idx : Nat} (hidx : idx < LIMB_COUNT_R32) (v : Int) :
    val136 (unitLimb136 idx v) = v * Int.ofNat (LIMB_BASE32 ^ idx) := by
  unfold val136 unitLimb136 limbWeight136
  let t : Fin LIMB_COUNT_R32 := ⟨idx, hidx⟩
  have hcongr :
      ((List.finRange LIMB_COUNT_R32).map fun c => (if c.val = idx then v else 0) * Int.ofNat (LIMB_BASE32 ^ c.val)) =
      ((List.finRange LIMB_COUNT_R32).map fun c => (if c = t then v else 0) * Int.ofNat (LIMB_BASE32 ^ c.val)) := by
    refine List.map_congr_left ?_
    intro c _
    by_cases hc : c = t
    · subst hc; simp [t]
    · have hne : c.val ≠ idx := fun hv => hc (Fin.ext hv)
      simp [hc, hne]
  rw [hcongr]
  exact listSumInt_map_ite v (fun c => Int.ofNat (LIMB_BASE32 ^ c.val)) t
    (List.finRange LIMB_COUNT_R32) (List.nodup_finRange LIMB_COUNT_R32) (List.mem_finRange t)

theorem val136_unadd_hom (a b : Kulisch136) :
    val136 (unadd136 a b) = val136 a - val136 b := by
  have h := val136_merge_hom (unadd136 a b) b
  rw [kulisch136_add_right_inv] at h
  omega

theorem kulisch136_600_orders_subnormal_counterfactual :
    let largePulse := unitLimb136 126 (2 ^ 14 : Int)
    let subnormalMetabolite := unitLimb136 0 3
    let cf := unadd136 (merge136 (merge136 zero136 largePulse) subnormalMetabolite) largePulse
    cf ⟨0, by decide⟩ = 3 ∧
    (∀ c : Fin LIMB_COUNT_R32, c.val ≠ 0 → cf c = 0) ∧
    val136 cf = 3 := by
  dsimp only
  have hcf_eq :
      unadd136 (merge136 (merge136 zero136 (unitLimb136 126 (2 ^ 14 : Int))) (unitLimb136 0 3))
        (unitLimb136 126 (2 ^ 14 : Int)) = unitLimb136 0 3 := by
    funext c
    unfold unadd136 merge136 zero136
    omega
  rw [hcf_eq]
  refine ⟨?_, ?_, ?_⟩
  · unfold unitLimb136; rfl
  · intro c hc; unfold unitLimb136; simp [hc]
  · rw [val136_unitLimb (by decide) 3]
    decide

/-! ## Pillar III: Per-Compilation Zero-Axiom Translation Certificate Schema -/

structure KernelCertSpec where
  radixBits : Nat
  limbCount : Nat
  bankCount : Nat
  phaseCount : Nat
  pipelineLat : Nat
  barrieredLaneMask : Nat
  status2Refused : Bool

def certValid (k : KernelCertSpec) : Prop :=
  k.radixBits = 32 ∧
  k.limbCount = 136 ∧
  k.bankCount = 8 ∧
  k.phaseCount = 4 ∧
  k.pipelineLat ≤ 4 ∧
  k.barrieredLaneMask = 7 ∧
  k.status2Refused = true

theorem translation_cert_obligations_sound (k : KernelCertSpec) (h : certValid k) :
    (k.pipelineLat + 3) / k.phaseCount ≤ 1 ∧
    k.limbCount * k.radixBits = 4352 ∧
    4298 < k.limbCount * k.radixBits ∧
    (∀ c0 j k' : Nat, j < 5 → k' < 5 → j ≠ k' → (c0 + j) % k.bankCount ≠ (c0 + k') % k.bankCount) ∧
    k.barrieredLaneMask = 7 ∧
    k.status2Refused = true := by
  rcases h with ⟨hr, hl, hb, hp, hlat, hm, hs⟩
  refine ⟨?_, ?_, ?_, ?_, hm, hs⟩
  · rw [hp]; omega
  · rw [hl, hr]
  · rw [hl, hr]; omega
  · intro c0 j k' hj hk hne; rw [hb]; omega

end Sounio.SCEpistemicSiliconTriad
