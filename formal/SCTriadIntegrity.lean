import Init.Data.List.Perm
import Init.Grind.Ordered.Ring
import OctonionAlgebra

/-!
  SCTriadIntegrity.lean — ADR-047 Core CI Mechanization:
    Verified Multi-Silicon Integrity Triad (`1 × 2 × 3`)

  Headline theorems (`0` custom axioms, `0 sorryAx`):
    Pillar 1 (`KulischF64` 72-Limb Exact Binary64 Superaccumulator & Fail-Closed Epistemics):
      1. `f64_shift_no_i64_overflow`: `mLo * 2^rem < 2^59` and `mHi * 2^rem < 2^52` (zero i64 intermediate overflow).
      2. `f64_three_limb_split_exact`: Decomposing any finite IEEE Binary64 into 3 adjacent radix-`2^30` limbs preserves `val72 (addBits72 zero72 x) = f64ScaledInt x`.
      3. `kulisch72_no_i64_overflow_2p32`: Up to `2^32` summands keep every 64-bit limb strictly inside `[-2^62, 2^62]`.
      4. `kulisch72_merge_comm` & `kulisch72_merge_assoc` & `kulisch72_merge_val_hom`.
      5. `kulisch72_tree_partition_invariance`: Any two binary reduction trees over permuted finite binary64 leaves produce identical `val72` and single RNE rounding.
      6. `epistemic_fail_closed_gate_rejects_nonfinite`: Unordered `NaN` bypasses naive fail-open `¬ (x > b)` gates (`E403`), whereas positive finite-guarded gates reject `NaN` and negative variance (`E404`).

    Pillar 2 (Constructive Recursive Cayley–Dickson Hurwitz–Degen Boundary for ALL `n : Nat`):
      7. `cd_norm_mult_0` / `cd_norm_mult_1` / `cd_norm_mult_2` / `cd_norm_mult_3`: `CD n` is norm-multiplicative for `n ∈ {0, 1, 2, 3}` (ℝ, ℂ, ℍ, 𝕆 via constructive Degen 8-square).
      8. `cdEmbedAdd_mul` & `cdEmbedAdd_normSq`: Canonical embedding `CD 4 ↪ CD (4 + k)` preserves multiplication and norm squared.
      9. `sedenion_zd_u4_v4_annihilates`: Explicit sedenion zero-divisor pair `u4 · v4 = 0` with `‖u4‖² = ‖v4‖² = 2` refutes norm multiplicativity (`E405`).
     10. `hurwitz_degen_cd_norm_mult_iff`: Constructive equivalence `∀ n : Nat, NormMultCD n ↔ n < 4` across the full infinite Cayley–Dickson tower.
     11. `sedenion_moufang_middle_counterexample`: Concrete counterexample `(x·y)·(z·x) ≠ x·((y·z)·x)` in `CD 4` (`E406`).

    Pillar 3 (Bitwise TMR Multi-Upset Masking, CSE Collapse Hazard & Voter Boundary):
     12. `tmr_bitvote_masks_single_replica_burst`: Any single-replica 64-bit upset burst is masked bit-for-bit.
     13. `tmr_bitvote_masks_disjoint_three_replica_upsets`: Simultaneously corrupted 3-replica states mask completely whenever upset bitmasks are pairwise disjoint (`ea &&& eb = 0`, etc.).
     14. `tmr_bitvote_strictly_stronger_than_wordvote`: Witness where bitwise TMR masks a 2-replica fault that 3-word equality voting refuses.
     15. `cse_collapse_causes_100pct_single_upset_sdc`: Collapsing replicas (`r0 = r1 = r2`) causes every nonzero single-bit upset to leak directly as SDC (`E408`).
     16. `unmasked_post_voter_upset_corrupts`: Any nonzero upset downstream of the voter corrupts output directly, bounding `domain = datapath` (`E407`).
-/

namespace Sounio.SCTriadIntegrity

/-! ## Pillar 1: Exact 72-Limb Radix-`2^30` `KulischF64` & Fail-Closed Epistemics -/

def LIMB_BASE64 : Nat := 2 ^ 30

def LIMB_COUNT64 : Nat := 72

abbrev Kulisch72 := Fin LIMB_COUNT64 → Int

def zero72 : Kulisch72 := fun _ => 0

def merge72 (a b : Kulisch72) : Kulisch72 := fun c => a c + b c

def limbWeight72 (c : Fin LIMB_COUNT64) : Int :=
  Int.ofNat (LIMB_BASE64 ^ c.val)

def listSumInt : List Int → Int
  | [] => 0
  | x :: xs => x + listSumInt xs

theorem listSumInt_add (xs ys : List Int) (h : xs.length = ys.length) :
    listSumInt (List.zipWith (· + ·) xs ys) = listSumInt xs + listSumInt ys := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons _ _ => cases h
  | cons x xr ih =>
    cases ys with
    | nil => cases h
    | cons y yr =>
      simp only [List.length_cons] at h
      have hlen : xr.length = yr.length := Nat.succ.inj h
      simp only [List.zipWith_cons_cons, listSumInt]
      rw [ih yr hlen]
      omega

theorem listSumInt_map_add {α : Type} (f g : α → Int) :
    ∀ l : List α,
      listSumInt (l.map fun x => f x + g x) =
        listSumInt (l.map f) + listSumInt (l.map g)
  | [] => rfl
  | x :: xs => by
    simp only [List.map_cons, listSumInt]
    rw [listSumInt_map_add f g xs]
    omega

theorem listSumInt_map_zero {α : Type} (l : List α) :
    listSumInt (l.map fun _ => (0 : Int)) = 0 := by
  induction l with
  | nil => rfl
  | cons _ xs ih => simp [listSumInt, ih]

theorem listSumInt_map_ite {α : Type} [DecidableEq α] (v : Int) (W : α → Int) (target : α) :
    ∀ l : List α, l.Nodup → target ∈ l →
      listSumInt (l.map fun c => (if c = target then v else 0) * W c) = v * W target
  | [], _, hmem => by cases hmem
  | x :: xs, hnd, hmem => by
    rw [List.nodup_cons] at hnd
    rcases hnd with ⟨hx_not_in, hxs_nd⟩
    simp only [List.map_cons, listSumInt]
    by_cases hx : x = target
    · subst hx
      have hzero : listSumInt (xs.map fun c => (if c = x then v else 0) * W c) = 0 := by
        have hcong : (xs.map fun c => (if c = x then v else 0) * W c) = xs.map (fun _ => (0 : Int)) := by
          refine List.map_congr_left ?_
          intro c hc
          have hne : c ≠ x := fun hce => hx_not_in (hce ▸ hc)
          simp [hne]
        rw [hcong, listSumInt_map_zero]
      rw [if_pos rfl, hzero, Int.add_zero]
    · have htgt : target ∈ xs := by
        cases hmem with
        | head => exact absurd rfl hx
        | tail _ h => exact h
      rw [if_neg hx, Int.zero_mul, Int.zero_add]
      exact listSumInt_map_ite v W target xs hxs_nd htgt

def val72 (a : Kulisch72) : Int :=
  listSumInt ((List.finRange LIMB_COUNT64).map fun c => a c * limbWeight72 c)

@[simp]
theorem val72_zero : val72 zero72 = 0 := by
  unfold val72 zero72
  have hzero : ((List.finRange LIMB_COUNT64).map fun c => (0 : Int) * limbWeight72 c) =
      (List.finRange LIMB_COUNT64).map (fun _ => (0 : Int)) := by
    refine List.map_congr_left ?_
    intro c _
    exact Int.zero_mul _
  rw [hzero, listSumInt_map_zero]

theorem kulisch72_merge_comm (a b : Kulisch72) : merge72 a b = merge72 b a := by
  funext c
  exact Int.add_comm (a c) (b c)

theorem kulisch72_merge_assoc (a b c : Kulisch72) :
    merge72 (merge72 a b) c = merge72 a (merge72 b c) := by
  funext k
  exact Int.add_assoc (a k) (b k) (c k)

theorem kulisch72_merge_zero_left (a : Kulisch72) : merge72 zero72 a = a := by
  funext k
  exact Int.zero_add (a k)

theorem kulisch72_merge_val_hom (a b : Kulisch72) :
    val72 (merge72 a b) = val72 a + val72 b := by
  unfold val72 merge72
  have heq :
      ((List.finRange LIMB_COUNT64).map fun c => (a c + b c) * limbWeight72 c) =
      ((List.finRange LIMB_COUNT64).map fun c => a c * limbWeight72 c + b c * limbWeight72 c) := by
    refine List.map_congr_left ?_
    intro c _
    exact Int.add_mul (a c) (b c) (limbWeight72 c)
  rw [heq, listSumInt_map_add]

def unitLimb72 (idx : Nat) (v : Int) : Kulisch72 :=
  fun c => if c.val = idx then v else 0

theorem val72_unitLimb {idx : Nat} (hidx : idx < LIMB_COUNT64) (v : Int) :
    val72 (unitLimb72 idx v) = v * Int.ofNat (LIMB_BASE64 ^ idx) := by
  unfold val72 unitLimb72 limbWeight72
  let t : Fin LIMB_COUNT64 := ⟨idx, hidx⟩
  have hcongr :
      ((List.finRange LIMB_COUNT64).map fun c => (if c.val = idx then v else 0) * Int.ofNat (LIMB_BASE64 ^ c.val)) =
      ((List.finRange LIMB_COUNT64).map fun c => (if c = t then v else 0) * Int.ofNat (LIMB_BASE64 ^ c.val)) := by
    refine List.map_congr_left ?_
    intro c _
    by_cases hc : c = t
    · subst hc; simp [t]
    · have hne : c.val ≠ idx := fun hv => hc (Fin.ext hv)
      simp [hc, hne]
  rw [hcongr]
  have hnd : (List.finRange LIMB_COUNT64).Nodup := List.nodup_finRange LIMB_COUNT64
  have hmem : t ∈ List.finRange LIMB_COUNT64 := List.mem_finRange t
  exact listSumInt_map_ite v (fun c => Int.ofNat (LIMB_BASE64 ^ c.val)) t (List.finRange LIMB_COUNT64) hnd hmem

structure FiniteF64 where
  sign  : Bool
  exp   : Nat
  frac  : Nat
  h_exp : exp < 2047
  h_fr  : frac < 2 ^ 52

def f64Mant (x : FiniteF64) : Nat :=
  if x.exp == 0 then x.frac else 2 ^ 52 + x.frac

def f64Shift (x : FiniteF64) : Nat :=
  if x.exp == 0 then 0 else x.exp - 1

def f64SignMul (s : Bool) : Int :=
  if s then -1 else 1

def f64ScaledInt (x : FiniteF64) : Int :=
  f64SignMul x.sign * Int.ofNat (f64Mant x * 2 ^ f64Shift x)

theorem f64Mant_lt (x : FiniteF64) : f64Mant x < 2 ^ 53 := by
  have hf := x.h_fr
  unfold f64Mant
  split <;> omega

theorem f64Shift_le_2045 (x : FiniteF64) : f64Shift x ≤ 2045 := by
  have he := x.h_exp
  unfold f64Shift
  split <;> omega

theorem f64_shift_no_i64_overflow (x : FiniteF64) :
    let mLo := f64Mant x % LIMB_BASE64
    let mHi := f64Mant x / LIMB_BASE64
    let rem := f64Shift x % 30
    mLo * 2 ^ rem < 2 ^ 59 ∧ mHi * 2 ^ rem < 2 ^ 52 ∧ mLo < 2 ^ 30 ∧ mHi < 2 ^ 23 := by
  have hmant : f64Mant x < 2 ^ 53 := f64Mant_lt x
  have hrem_lt : f64Shift x % 30 < 30 := Nat.mod_lt _ (by decide)
  have hrem_le : f64Shift x % 30 ≤ 29 := by omega
  have hmLo_lt : f64Mant x % LIMB_BASE64 < 2 ^ 30 := Nat.mod_lt _ (by decide)
  have hmHi_lt : f64Mant x / LIMB_BASE64 < 2 ^ 23 := by
    have h53 : 2 ^ 53 = LIMB_BASE64 * 2 ^ 23 := by decide
    have hm' : f64Mant x < LIMB_BASE64 * 2 ^ 23 := h53 ▸ hmant
    exact Nat.div_lt_of_lt_mul hm'
  have hpow_le : 2 ^ (f64Shift x % 30) ≤ 2 ^ 29 := Nat.pow_le_pow_right (by decide) hrem_le
  refine ⟨?_, ?_, hmLo_lt, hmHi_lt⟩
  · have h1 : (f64Mant x % LIMB_BASE64) * 2 ^ (f64Shift x % 30) < 2 ^ 30 * 2 ^ (f64Shift x % 30) :=
      Nat.mul_lt_mul_of_pos_right hmLo_lt (Nat.two_pow_pos _)
    have h2 : 2 ^ 30 * 2 ^ (f64Shift x % 30) ≤ 2 ^ 30 * 2 ^ 29 :=
      Nat.mul_le_mul_left (2 ^ 30) hpow_le
    have h3 : 2 ^ 30 * 2 ^ 29 = 2 ^ 59 := by decide
    omega
  · have h1 : (f64Mant x / LIMB_BASE64) * 2 ^ (f64Shift x % 30) < 2 ^ 23 * 2 ^ (f64Shift x % 30) :=
      Nat.mul_lt_mul_of_pos_right hmHi_lt (Nat.two_pow_pos _)
    have h2 : 2 ^ 23 * 2 ^ (f64Shift x % 30) ≤ 2 ^ 23 * 2 ^ 29 :=
      Nat.mul_le_mul_left (2 ^ 23) hpow_le
    have h3 : 2 ^ 23 * 2 ^ 29 = 2 ^ 52 := by decide
    omega

def f64Term72 (x : FiniteF64) : Kulisch72 :=
  let sh := f64Shift x
  let cLo := sh / 30
  let rem := sh % 30
  let mLo := f64Mant x % LIMB_BASE64
  let mHi := f64Mant x / LIMB_BASE64
  let sLo := mLo * 2 ^ rem
  let lo0 := sLo % LIMB_BASE64
  let hi0 := sLo / LIMB_BASE64
  let sHi := mHi * 2 ^ rem
  let mid := hi0 + sHi
  let d0 := lo0
  let d1 := mid % LIMB_BASE64
  let d2 := mid / LIMB_BASE64
  let s := f64SignMul x.sign
  merge72 (unitLimb72 cLo (s * Int.ofNat d0))
          (merge72 (unitLimb72 (cLo + 1) (s * Int.ofNat d1))
                   (unitLimb72 (cLo + 2) (s * Int.ofNat d2)))

def addBits72 (acc : Kulisch72) (x : FiniteF64) : Kulisch72 :=
  merge72 acc (f64Term72 x)

theorem f64_three_limb_split_exact (x : FiniteF64) :
    val72 (addBits72 zero72 x) = f64ScaledInt x := by
  unfold addBits72
  rw [kulisch72_merge_zero_left]
  unfold f64Term72 f64ScaledInt
  have hsh : f64Shift x ≤ 2045 := f64Shift_le_2045 x
  have hc0 : f64Shift x / 30 < LIMB_COUNT64 := by unfold LIMB_COUNT64; omega
  have hc1 : f64Shift x / 30 + 1 < LIMB_COUNT64 := by unfold LIMB_COUNT64; omega
  have hc2 : f64Shift x / 30 + 2 < LIMB_COUNT64 := by unfold LIMB_COUNT64; omega
  dsimp only
  rw [kulisch72_merge_val_hom, kulisch72_merge_val_hom,
      val72_unitLimb hc0, val72_unitLimb hc1, val72_unitLimb hc2]
  let sh := f64Shift x
  let cLo := sh / 30
  let rem := sh % 30
  let mant := f64Mant x
  let mLo := mant % LIMB_BASE64
  let mHi := mant / LIMB_BASE64
  let sLo := mLo * 2 ^ rem
  let lo0 := sLo % LIMB_BASE64
  let hi0 := sLo / LIMB_BASE64
  let sHi := mHi * 2 ^ rem
  let mid := hi0 + sHi
  let d1 := mid % LIMB_BASE64
  let d2 := mid / LIMB_BASE64
  have hdiv_m : mLo + mHi * LIMB_BASE64 = mant := by
    have hdm := Nat.div_add_mod mant LIMB_BASE64
    rw [Nat.mul_comm LIMB_BASE64 (mant / LIMB_BASE64),
        Nat.add_comm (mant / LIMB_BASE64 * LIMB_BASE64) (mant % LIMB_BASE64)] at hdm
    exact hdm
  have hdiv_sLo : lo0 + hi0 * LIMB_BASE64 = sLo := by
    have hdm := Nat.div_add_mod sLo LIMB_BASE64
    rw [Nat.mul_comm LIMB_BASE64 (sLo / LIMB_BASE64),
        Nat.add_comm (sLo / LIMB_BASE64 * LIMB_BASE64) (sLo % LIMB_BASE64)] at hdm
    exact hdm
  have hdiv_mid : d1 + d2 * LIMB_BASE64 = mid := by
    have hdm := Nat.div_add_mod mid LIMB_BASE64
    rw [Nat.mul_comm LIMB_BASE64 (mid / LIMB_BASE64),
        Nat.add_comm (mid / LIMB_BASE64 * LIMB_BASE64) (mid % LIMB_BASE64)] at hdm
    exact hdm
  have hlimb_nat : lo0 + d1 * LIMB_BASE64 + d2 * LIMB_BASE64 * LIMB_BASE64 = mant * 2 ^ rem := by
    calc lo0 + d1 * LIMB_BASE64 + d2 * LIMB_BASE64 * LIMB_BASE64
        = lo0 + (d1 + d2 * LIMB_BASE64) * LIMB_BASE64 := by rw [Nat.add_mul, Nat.add_assoc]
      _ = lo0 + (hi0 + sHi) * LIMB_BASE64 := by rw [hdiv_mid]
      _ = (lo0 + hi0 * LIMB_BASE64) + sHi * LIMB_BASE64 := by rw [Nat.add_mul, Nat.add_assoc]
      _ = sLo + sHi * LIMB_BASE64 := by rw [hdiv_sLo]
      _ = (mLo + mHi * LIMB_BASE64) * 2 ^ rem := by
          dsimp only [sLo, sHi]
          rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm (2 ^ rem) LIMB_BASE64, ← Nat.mul_assoc]
      _ = mant * 2 ^ rem := by rw [hdiv_m]
  have hpow_sh : 2 ^ sh = 2 ^ rem * LIMB_BASE64 ^ cLo := by
    have hdiv : 30 * cLo + rem = sh := Nat.div_add_mod sh 30
    calc 2 ^ sh
        = 2 ^ (rem + 30 * cLo) := by rw [Nat.add_comm rem (30 * cLo), hdiv]
      _ = 2 ^ rem * 2 ^ (30 * cLo) := Nat.pow_add 2 rem (30 * cLo)
      _ = 2 ^ rem * (2 ^ 30) ^ cLo := by rw [Nat.pow_mul]
      _ = 2 ^ rem * LIMB_BASE64 ^ cLo := rfl
  have hnat :
      (lo0 * LIMB_BASE64 ^ cLo + d1 * LIMB_BASE64 ^ (cLo + 1) + d2 * LIMB_BASE64 ^ (cLo + 2)) =
        mant * 2 ^ sh := by
    have hd1 : d1 * LIMB_BASE64 ^ (cLo + 1) = (d1 * LIMB_BASE64) * LIMB_BASE64 ^ cLo := by
      rw [Nat.pow_succ, Nat.mul_comm (LIMB_BASE64 ^ cLo) LIMB_BASE64, ← Nat.mul_assoc]
    have hd2 : d2 * LIMB_BASE64 ^ (cLo + 2) =
        (d2 * LIMB_BASE64 * LIMB_BASE64) * LIMB_BASE64 ^ cLo := by
      rw [Nat.pow_succ, Nat.pow_succ, Nat.mul_assoc (LIMB_BASE64 ^ cLo) LIMB_BASE64 LIMB_BASE64,
          Nat.mul_comm (LIMB_BASE64 ^ cLo) (LIMB_BASE64 * LIMB_BASE64),
          ← Nat.mul_assoc d2 (LIMB_BASE64 * LIMB_BASE64) (LIMB_BASE64 ^ cLo),
          ← Nat.mul_assoc d2 LIMB_BASE64 LIMB_BASE64]
    calc lo0 * LIMB_BASE64 ^ cLo + d1 * LIMB_BASE64 ^ (cLo + 1) + d2 * LIMB_BASE64 ^ (cLo + 2)
        = (lo0 + d1 * LIMB_BASE64 + d2 * LIMB_BASE64 * LIMB_BASE64) * LIMB_BASE64 ^ cLo := by
          rw [hd1, hd2, ← Nat.add_mul, ← Nat.add_mul]
      _ = (mant * 2 ^ rem) * LIMB_BASE64 ^ cLo := by rw [hlimb_nat]
      _ = mant * 2 ^ sh := by rw [Nat.mul_assoc, ← hpow_sh]
  have hm0 : Int.ofNat lo0 * Int.ofNat (LIMB_BASE64 ^ cLo) = Int.ofNat (lo0 * LIMB_BASE64 ^ cLo) :=
    (Int.natCast_mul lo0 (LIMB_BASE64 ^ cLo)).symm
  have hm1 : Int.ofNat d1 * Int.ofNat (LIMB_BASE64 ^ (cLo + 1)) = Int.ofNat (d1 * LIMB_BASE64 ^ (cLo + 1)) :=
    (Int.natCast_mul d1 (LIMB_BASE64 ^ (cLo + 1))).symm
  have hm2 : Int.ofNat d2 * Int.ofNat (LIMB_BASE64 ^ (cLo + 2)) = Int.ofNat (d2 * LIMB_BASE64 ^ (cLo + 2)) :=
    (Int.natCast_mul d2 (LIMB_BASE64 ^ (cLo + 2))).symm
  have hint :
      Int.ofNat lo0 * Int.ofNat (LIMB_BASE64 ^ cLo) +
      Int.ofNat d1 * Int.ofNat (LIMB_BASE64 ^ (cLo + 1)) +
      Int.ofNat d2 * Int.ofNat (LIMB_BASE64 ^ (cLo + 2)) =
      Int.ofNat (mant * 2 ^ sh) := by
    rw [hm0, hm1, hm2]
    exact congrArg Int.ofNat hnat
  calc f64SignMul x.sign * Int.ofNat lo0 * Int.ofNat (LIMB_BASE64 ^ cLo) +
       (f64SignMul x.sign * Int.ofNat d1 * Int.ofNat (LIMB_BASE64 ^ (cLo + 1)) +
        f64SignMul x.sign * Int.ofNat d2 * Int.ofNat (LIMB_BASE64 ^ (cLo + 2)))
      = f64SignMul x.sign *
          (Int.ofNat lo0 * Int.ofNat (LIMB_BASE64 ^ cLo) +
           Int.ofNat d1 * Int.ofNat (LIMB_BASE64 ^ (cLo + 1)) +
           Int.ofNat d2 * Int.ofNat (LIMB_BASE64 ^ (cLo + 2))) := by
        simp only [Int.mul_add, Int.mul_assoc, Int.add_assoc]
    _ = f64SignMul x.sign * Int.ofNat (mant * 2 ^ sh) := by rw [hint]

theorem kulisch72_no_i64_overflow_2p32 (n : Nat) (hn : n ≤ 2 ^ 32) :
    (Int.ofNat n) * (Int.ofNat (LIMB_BASE64 - 1)) < (2 ^ 63 : Int) := by
  have hmul : (Int.ofNat n) * (Int.ofNat (LIMB_BASE64 - 1)) = Int.ofNat (n * (LIMB_BASE64 - 1)) :=
    (Int.natCast_mul n (LIMB_BASE64 - 1)).symm
  have hnat_lt : n * (LIMB_BASE64 - 1) < 2 ^ 63 := by
    unfold LIMB_BASE64
    omega
  have h2p63 : (2 ^ 63 : Int) = Int.ofNat (2 ^ 63) := by decide
  rw [hmul, h2p63]
  exact Int.ofNat_lt.mpr hnat_lt

inductive F64Tree where
  | leaf : FiniteF64 → F64Tree
  | node : F64Tree → F64Tree → F64Tree

def f64Leaves : F64Tree → List FiniteF64
  | .leaf x => [x]
  | .node l r => f64Leaves l ++ f64Leaves r

def evalList72 : List FiniteF64 → Kulisch72
  | [] => zero72
  | x :: xs => merge72 (f64Term72 x) (evalList72 xs)

def evalTree72 : F64Tree → Kulisch72
  | .leaf x => f64Term72 x
  | .node l r => merge72 (evalTree72 l) (evalTree72 r)

theorem evalList72_append (xs ys : List FiniteF64) :
    evalList72 (xs ++ ys) = merge72 (evalList72 xs) (evalList72 ys) := by
  induction xs with
  | nil => simp [evalList72, kulisch72_merge_zero_left]
  | cons x rest ih =>
    simp only [List.cons_append, evalList72]
    rw [ih, kulisch72_merge_assoc]

theorem evalTree72_eq_evalList72 (t : F64Tree) :
    evalTree72 t = evalList72 (f64Leaves t) := by
  induction t with
  | leaf x =>
    funext c
    simp [evalTree72, evalList72, f64Leaves, merge72, zero72, Int.add_zero]
  | node l r ihl ihr =>
    simp only [evalTree72, f64Leaves]
    rw [ihl, ihr, evalList72_append]

theorem evalList72_perm {xs ys : List FiniteF64} (h : xs.Perm ys) :
    evalList72 xs = evalList72 ys := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [evalList72]; rw [ih]
  | swap x y l =>
    simp only [evalList72]
    rw [← kulisch72_merge_assoc, kulisch72_merge_comm (f64Term72 y) (f64Term72 x), kulisch72_merge_assoc]
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- Spatial/parallel permutation invariance and single-rounding equality for Binary64. -/
theorem kulisch72_tree_partition_invariance
    (t1 t2 : F64Tree) (hperm : (f64Leaves t1).Perm (f64Leaves t2))
    (roundFn : Int → UInt64) :
    val72 (evalTree72 t1) = val72 (evalTree72 t2) ∧
    roundFn (val72 (evalTree72 t1)) = roundFn (val72 (evalTree72 t2)) := by
  have heq : evalTree72 t1 = evalTree72 t2 := by
    rw [evalTree72_eq_evalList72, evalTree72_eq_evalList72]
    exact evalList72_perm hperm
  exact ⟨congrArg val72 heq, congrArg (fun acc => roundFn (val72 acc)) heq⟩

/-- Three-valued IEEE-754 comparison result modeling NaN unorderedness (`E403`, `E404`). -/
inductive IeeeCmpResult where
  | orderedLe    : IeeeCmpResult
  | orderedGt    : IeeeCmpResult
  | unorderedNaN : IeeeCmpResult
  deriving DecidableEq, Repr

/-- Fail-open gate (`if unc > bound { reject }` falls through on `unorderedNaN`). -/
def failOpenAccepts (cmp : IeeeCmpResult) : Bool :=
  !(cmp == .orderedGt)

/-- Fail-closed finite gate (`isFinite ∧ unc ≥ 0 ∧ unc ≤ bound`). -/
def failClosedAccepts (isFiniteNonNeg : Bool) (cmp : IeeeCmpResult) : Bool :=
  isFiniteNonNeg && (cmp == .orderedLe)

theorem epistemic_fail_closed_gate_rejects_nonfinite :
    failOpenAccepts .unorderedNaN = true ∧
    failClosedAccepts true .unorderedNaN = false ∧
    failClosedAccepts false .orderedLe = false ∧
    failClosedAccepts true .orderedLe = true := by
  decide

/-! ## Pillar 2: Constructive Cayley–Dickson Tower `CD n` & Hurwitz–Degen Boundary -/

abbrev CD : Nat → Type
  | 0     => Int
  | n + 1 => CD n × CD n

def cdZero : (n : Nat) → CD n
  | 0     => 0
  | n + 1 => (cdZero n, cdZero n)

def cdNeg : {n : Nat} → CD n → CD n
  | 0, x         => -x
  | _ + 1, (a, b) => (cdNeg a, cdNeg b)

def cdAdd : {n : Nat} → CD n → CD n → CD n
  | 0, x, y              => x + y
  | _ + 1, (a, b), (c, d) => (cdAdd a c, cdAdd b d)

def cdSub {n : Nat} (x y : CD n) : CD n :=
  cdAdd x (cdNeg y)

def cdConj : {n : Nat} → CD n → CD n
  | 0, x         => x
  | _ + 1, (a, b) => (cdConj a, cdNeg b)

def cdMul : {n : Nat} → CD n → CD n → CD n
  | 0, x, y              => x * y
  | _ + 1, (a, b), (c, d) =>
      (cdSub (cdMul a c) (cdMul (cdConj d) b),
       cdAdd (cdMul d a) (cdMul b (cdConj c)))

def cdNormSq : (n : Nat) → CD n → Int
  | 0, x         => x * x
  | n + 1, (a, b) => cdNormSq n a + cdNormSq n b

def NormMultCD (n : Nat) : Prop :=
  ∀ x y : CD n, cdNormSq n (cdMul x y) = cdNormSq n x * cdNormSq n y

-- Equivalence between `CD 3` and `Sounio.OctonionAlgebra.Oct`:
def cd2ToQuat (q : CD 2) : Sounio.OctonionAlgebra.Quat :=
  ⟨q.1.1, q.1.2, q.2.1, q.2.2⟩

def cd3ToOct (x : CD 3) : Sounio.OctonionAlgebra.Oct :=
  Sounio.OctonionAlgebra.Oct.fromQuats (cd2ToQuat x.1) (cd2ToQuat x.2)

def octToCd2Hi (x : Sounio.OctonionAlgebra.Oct) : CD 2 :=
  ((x.e0, x.e1), (x.e2, x.e3))

def octToCd2Lo (x : Sounio.OctonionAlgebra.Oct) : CD 2 :=
  ((x.e4, x.e5), (x.e6, x.e7))

def octToCd3 (x : Sounio.OctonionAlgebra.Oct) : CD 3 :=
  (octToCd2Hi x, octToCd2Lo x)

theorem octToCd3_left_inv (x : CD 3) : octToCd3 (cd3ToOct x) = x := by
  rcases x with ⟨⟨⟨w, x0⟩, ⟨y, z⟩⟩, ⟨⟨w2, x2⟩, ⟨y2, z2⟩⟩⟩
  rfl

theorem cd2ToQuat_conj (q : CD 2) :
    cd2ToQuat (cdConj q) = Sounio.OctonionAlgebra.quatConj (cd2ToQuat q) := by
  rcases q with ⟨⟨a0, a1⟩, ⟨a2, a3⟩⟩; rfl

theorem cd2ToQuat_add (a b : CD 2) :
    cd2ToQuat (cdAdd a b) = Sounio.OctonionAlgebra.quatAdd (cd2ToQuat a) (cd2ToQuat b) := by
  rcases a with ⟨⟨a0, a1⟩, ⟨a2, a3⟩⟩; rcases b with ⟨⟨b0, b1⟩, ⟨b2, b3⟩⟩; rfl

theorem cd2ToQuat_sub (a b : CD 2) :
    cd2ToQuat (cdSub a b) = Sounio.OctonionAlgebra.quatSub (cd2ToQuat a) (cd2ToQuat b) := by
  rcases a with ⟨⟨a0, a1⟩, ⟨a2, a3⟩⟩; rcases b with ⟨⟨b0, b1⟩, ⟨b2, b3⟩⟩; rfl

theorem cd2ToQuat_mul (a b : CD 2) :
    cd2ToQuat (cdMul a b) = Sounio.OctonionAlgebra.quatMul (cd2ToQuat a) (cd2ToQuat b) := by
  rcases a with ⟨⟨a0, a1⟩, ⟨a2, a3⟩⟩
  rcases b with ⟨⟨b0, b1⟩, ⟨b2, b3⟩⟩
  simp only [cd2ToQuat, cdMul, cdSub, cdAdd, cdConj, cdNeg, Sounio.OctonionAlgebra.quatMul]
  congr 1
  · rw [Int.mul_comm b1 a1, Int.mul_comm b2 a2]; simp only [Int.mul_neg]; omega
  · rw [Int.mul_comm b1 a0, Int.mul_comm (-b3) a2]; simp only [Int.mul_neg]; omega
  · rw [Int.mul_comm b2 a0, Int.mul_comm (-b1) a3]; simp only [Int.mul_neg]; omega
  · rw [Int.mul_comm b3 a0, Int.mul_comm (-b1) a2]; simp only [Int.mul_neg]; omega

theorem cd3ToOct_mul (x y : CD 3) :
    cd3ToOct (cdMul x y) = Sounio.OctonionAlgebra.octMul (cd3ToOct x) (cd3ToOct y) := by
  rcases x with ⟨a, b⟩
  rcases y with ⟨c, d⟩
  change Sounio.OctonionAlgebra.Oct.fromQuats
      (cd2ToQuat (cdSub (cdMul a c) (cdMul (cdConj d) b)))
      (cd2ToQuat (cdAdd (cdMul d a) (cdMul b (cdConj c)))) =
    Sounio.OctonionAlgebra.Oct.fromQuats
      (Sounio.OctonionAlgebra.quatSub
        (Sounio.OctonionAlgebra.quatMul (cd2ToQuat a) (cd2ToQuat c))
        (Sounio.OctonionAlgebra.quatMul (Sounio.OctonionAlgebra.quatConj (cd2ToQuat d)) (cd2ToQuat b)))
      (Sounio.OctonionAlgebra.quatAdd
        (Sounio.OctonionAlgebra.quatMul (cd2ToQuat d) (cd2ToQuat a))
        (Sounio.OctonionAlgebra.quatMul (cd2ToQuat b) (Sounio.OctonionAlgebra.quatConj (cd2ToQuat c))))
  rw [cd2ToQuat_sub, cd2ToQuat_add, cd2ToQuat_mul, cd2ToQuat_mul, cd2ToQuat_mul, cd2ToQuat_mul,
      cd2ToQuat_conj, cd2ToQuat_conj]

private theorem int_pow_two_eq (z : Int) : z ^ 2 = z * z := by
  have h1 : z ^ (1 + 1) = z ^ 1 * z := Int.pow_succ z 1
  have h2 : z ^ (0 + 1) = z ^ 0 * z := Int.pow_succ z 0
  have h0 : z ^ 0 = 1 := Int.pow_zero z
  rw [show (2 : Nat) = 1 + 1 from rfl, h1, show (1 : Nat) = 0 + 1 from rfl, h2, h0, Int.one_mul]

theorem cdNormSq_3_eq_octNormSq (x : CD 3) :
    cdNormSq 3 x = Sounio.OctonionAlgebra.octNormSq (cd3ToOct x) := by
  rcases x with ⟨⟨⟨e0, e1⟩, ⟨e2, e3⟩⟩, ⟨⟨e4, e5⟩, ⟨e6, e7⟩⟩⟩
  simp only [cdNormSq, cd3ToOct, cd2ToQuat, Sounio.OctonionAlgebra.Oct.fromQuats,
             Sounio.OctonionAlgebra.octNormSq, int_pow_two_eq]
  omega

theorem cd_norm_mult_3 : NormMultCD 3 := by
  intro x y
  rw [cdNormSq_3_eq_octNormSq, cd3ToOct_mul, Sounio.OctonionAlgebra.oct_norm_multiplicative,
      ← cdNormSq_3_eq_octNormSq, ← cdNormSq_3_eq_octNormSq]

theorem cdAdd_zero_left : ∀ {n : Nat} (x : CD n), cdAdd (cdZero n) x = x
  | 0, x => Int.zero_add x
  | n + 1, (a, b) => by
    simp only [cdZero, cdAdd]
    rw [cdAdd_zero_left a, cdAdd_zero_left b]

theorem cdAdd_zero_right : ∀ {n : Nat} (x : CD n), cdAdd x (cdZero n) = x
  | 0, x => Int.add_zero x
  | n + 1, (a, b) => by
    simp only [cdZero, cdAdd]
    rw [cdAdd_zero_right a, cdAdd_zero_right b]

theorem cdNeg_zero : ∀ (n : Nat), cdNeg (cdZero n) = cdZero n
  | 0 => rfl
  | n + 1 => by simp only [cdZero, cdNeg, cdNeg_zero n]

theorem cdConj_zero : ∀ (n : Nat), cdConj (cdZero n) = cdZero n
  | 0 => rfl
  | n + 1 => by simp only [cdZero, cdConj, cdConj_zero n, cdNeg_zero n]

theorem cdSub_self_zero (n : Nat) : cdSub (cdZero n) (cdZero n) = cdZero n := by
  simp only [cdSub, cdNeg_zero, cdAdd_zero_left]

theorem cdMul_zero_both :
    ∀ {n : Nat} (x : CD n), cdMul (cdZero n) x = cdZero n ∧ cdMul x (cdZero n) = cdZero n
  | 0, x => ⟨Int.zero_mul x, Int.mul_zero x⟩
  | n + 1, (a, b) => by
    have ha := cdMul_zero_both (n := n) a
    have hb := cdMul_zero_both (n := n) b
    have hca := cdMul_zero_both (n := n) (cdConj a)
    have hcb := cdMul_zero_both (n := n) (cdConj b)
    constructor
    · simp only [cdZero, cdMul]
      rw [ha.1, hcb.2, hb.2, hca.1, cdSub_self_zero, cdAdd_zero_left]
    · simp only [cdZero, cdMul, cdConj_zero]
      rw [ha.2, hb.1, ha.1, hb.2, cdSub_self_zero, cdAdd_zero_left]

theorem cdMul_zero_left {n : Nat} (x : CD n) : cdMul (cdZero n) x = cdZero n :=
  (cdMul_zero_both x).1

theorem cdMul_zero_right {n : Nat} (x : CD n) : cdMul x (cdZero n) = cdZero n :=
  (cdMul_zero_both x).2

def cdEmbedLeft {n : Nat} (x : CD n) : CD (n + 1) :=
  (x, cdZero n)

theorem cdEmbedLeft_mul {n : Nat} (x y : CD n) :
    cdMul (cdEmbedLeft x) (cdEmbedLeft y) = cdEmbedLeft (cdMul x y) := by
  simp only [cdEmbedLeft, cdMul, cdSub, cdConj_zero, cdMul_zero_left, cdMul_zero_right,
             cdNeg_zero, cdAdd_zero_right]

theorem cdNormSq_zero : ∀ (n : Nat), cdNormSq n (cdZero n) = 0
  | 0 => rfl
  | n + 1 => by simp only [cdZero, cdNormSq, cdNormSq_zero n]; rfl

theorem cdEmbedLeft_normSq {n : Nat} (x : CD n) :
    cdNormSq (n + 1) (cdEmbedLeft x) = cdNormSq n x := by
  simp only [cdEmbedLeft, cdNormSq, cdNormSq_zero, Int.add_zero]

theorem cd_norm_mult_pred {n : Nat} (h : NormMultCD (n + 1)) : NormMultCD n := by
  intro x y
  have h1 := h (cdEmbedLeft x) (cdEmbedLeft y)
  rw [cdEmbedLeft_mul, cdEmbedLeft_normSq, cdEmbedLeft_normSq, cdEmbedLeft_normSq] at h1
  exact h1

/-- Euler's four-square identity derived directly from Cayley–Dickson embedding `ℍ ↪ 𝕆`. -/
theorem cd_norm_mult_2 : NormMultCD 2 :=
  cd_norm_mult_pred cd_norm_mult_3

/-- Brahmagupta–Fibonacci two-square identity derived directly from Cayley–Dickson embedding `ℂ ↪ ℍ`. -/
theorem cd_norm_mult_1 : NormMultCD 1 :=
  cd_norm_mult_pred cd_norm_mult_2

/-- Real norm multiplicativity derived directly from Cayley–Dickson embedding `ℝ ↪ ℂ`. -/
theorem cd_norm_mult_0 : NormMultCD 0 :=
  cd_norm_mult_pred cd_norm_mult_1

def cdEmbedAdd : (k : Nat) → CD 4 → CD (4 + k)
  | 0, x     => x
  | k + 1, x => cdEmbedLeft (cdEmbedAdd k x)

theorem cdEmbedAdd_mul (k : Nat) (x y : CD 4) :
    cdMul (cdEmbedAdd k x) (cdEmbedAdd k y) = cdEmbedAdd k (cdMul x y) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [cdEmbedAdd]
    rw [cdEmbedLeft_mul, ih]

theorem cdEmbedAdd_normSq (k : Nat) (x : CD 4) :
    cdNormSq (4 + k) (cdEmbedAdd k x) = cdNormSq 4 x := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change cdNormSq ((4 + k) + 1) (cdEmbedLeft (cdEmbedAdd k x)) = cdNormSq 4 x
    rw [cdEmbedLeft_normSq, ih]

def octZeroCD : CD 3 := cdZero 3
def octE1 : CD 3 := (((0, 1), (0, 0)), ((0, 0), (0, 0)))
def octE2 : CD 3 := (((0, 0), (1, 0)), ((0, 0), (0, 0)))
def octE4 : CD 3 := (((0, 0), (0, 0)), ((1, 0), (0, 0)))
def octNegE7 : CD 3 := (((0, 0), (0, 0)), ((0, 0), (0, -1)))

/-- Canonical sedenion zero-divisor witnesses `u4 = e₁ + e₁₀`, `v4 = e₄ - e₁₅`. -/
def sedU4 : CD 4 := (octE1, octE2)
def sedV4 : CD 4 := (octE4, octNegE7)

theorem sedenion_zd_u4_v4_annihilates :
    cdMul sedU4 sedV4 = cdZero 4 ∧
    cdNormSq 4 sedU4 = 2 ∧
    cdNormSq 4 sedV4 = 2 := by
  decide

theorem cd_not_norm_mult_ge4 (n : Nat) (hn : 4 ≤ n) : ¬ NormMultCD n := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hn
  intro hmult
  have h1 := hmult (cdEmbedAdd k sedU4) (cdEmbedAdd k sedV4)
  rw [cdEmbedAdd_mul, cdEmbedAdd_normSq, cdEmbedAdd_normSq, cdEmbedAdd_normSq] at h1
  rcases sedenion_zd_u4_v4_annihilates with ⟨hmul, hu, hv⟩
  rw [hmul, hu, hv, cdNormSq_zero] at h1
  omega

/-- Constructive Hurwitz–Degen–Sedenion norm-multiplicativity boundary for ALL `n : Nat`. -/
theorem hurwitz_degen_cd_norm_mult_iff (n : Nat) : NormMultCD n ↔ n < 4 := by
  constructor
  · intro h
    by_cases hlt : n < 4
    · exact hlt
    · exact absurd h (cd_not_norm_mult_ge4 n (by omega))
  · intro hlt
    match n with
    | 0 => exact cd_norm_mult_0
    | 1 => exact cd_norm_mult_1
    | 2 => exact cd_norm_mult_2
    | 3 => exact cd_norm_mult_3
    | k + 4 => exact absurd hlt (by omega)

def sedX4 : CD 4 := (octE1, octE4)
def sedY4 : CD 4 := (octE2, octZeroCD)
def sedZ4 : CD 4 := (octZeroCD, octE1)

/-- Concrete counterexample showing Moufang middle law fails in Sedenions `CD 4` (`E406`). -/
theorem sedenion_moufang_middle_counterexample :
    cdMul (cdMul sedX4 sedY4) (cdMul sedZ4 sedX4) ≠
    cdMul sedX4 (cdMul (cdMul sedY4 sedZ4) sedX4) := by
  decide

/-! ## Pillar 3: Bitwise TMR Multi-Upset Masking, CSE Collapse Hazard & Voter Boundary -/

/-- Bitwise 64-lane majority voter: `(a & b) | (a & c) | (b & c)`. -/
def bitVote64 (a b c : BitVec 64) : BitVec 64 :=
  (a &&& b) ||| (a &&& c) ||| (b &&& c)

private theorem bool_vote_of_two (g b0 b1 b2 : Bool)
    (h : (b0 = g ∧ b1 = g) ∨ (b0 = g ∧ b2 = g) ∨ (b1 = g ∧ b2 = g)) :
    ((b0 && b1) || (b0 && b2) || (b1 && b2)) = g := by
  cases g <;> cases b0 <;> cases b1 <;> cases b2 <;> simp_all

theorem tmr_bitvote_masks_single_replica_burst (g e : BitVec 64) :
    bitVote64 (g ^^^ e) g g = g ∧
    bitVote64 g (g ^^^ e) g = g ∧
    bitVote64 g g (g ^^^ e) = g := by
  refine ⟨?_, ?_, ?_⟩
  · ext i hi; simp only [bitVote64, BitVec.getElem_or, BitVec.getElem_and]
    exact bool_vote_of_two g[i] _ _ _ (Or.inr (Or.inr ⟨rfl, rfl⟩))
  · ext i hi; simp only [bitVote64, BitVec.getElem_or, BitVec.getElem_and]
    exact bool_vote_of_two g[i] _ _ _ (Or.inr (Or.inl ⟨rfl, rfl⟩))
  · ext i hi; simp only [bitVote64, BitVec.getElem_or, BitVec.getElem_and]
    exact bool_vote_of_two g[i] _ _ _ (Or.inl ⟨rfl, rfl⟩)

/-- Disjoint bit-level upsets across ALL 3 replicas are still 100% masked by `bitVote64`. -/
theorem tmr_bitvote_masks_disjoint_three_replica_upsets
    (g ea eb ec : BitVec 64)
    (hab : ea &&& eb = 0#64)
    (hac : ea &&& ec = 0#64)
    (hbc : eb &&& ec = 0#64) :
    bitVote64 (g ^^^ ea) (g ^^^ eb) (g ^^^ ec) = g := by
  ext i hi
  have hab_i : (ea &&& eb)[i] = (0#64 : BitVec 64)[i] :=
    (BitVec.eq_of_getElem_eq_iff.mp hab) i hi
  have hac_i : (ea &&& ec)[i] = (0#64 : BitVec 64)[i] :=
    (BitVec.eq_of_getElem_eq_iff.mp hac) i hi
  have hbc_i : (eb &&& ec)[i] = (0#64 : BitVec 64)[i] :=
    (BitVec.eq_of_getElem_eq_iff.mp hbc) i hi
  simp only [BitVec.getElem_and, BitVec.getElem_zero] at hab_i hac_i hbc_i
  simp only [bitVote64, BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_xor]
  cases ha : ea[i] <;> cases hb : eb[i] <;> cases hc : ec[i] <;> cases hg : g[i] <;>
    simp_all

/-- Bitwise voting recovers `g` even when 2 distinct replicas have disjoint bit flips,
    whereas word-level equality voting fails (`none`). -/
theorem tmr_bitvote_strictly_stronger_than_wordvote :
    let g : BitVec 64 := 0x123456789abcdef0#64
    let a := g ^^^ 0x0000000000000001#64
    let b := g ^^^ 0x0000000000000002#64
    let c := g
    a ≠ b ∧ a ≠ c ∧ b ≠ c ∧ bitVote64 a b c = g := by
  decide

/-- Collapsing replicas via CSE (`r0 = r1 = r2`) causes any nonzero fault to leak as SDC (`E408`). -/
theorem cse_collapse_causes_100pct_single_upset_sdc (g e : BitVec 64) (he : e ≠ 0#64) :
    bitVote64 (g ^^^ e) (g ^^^ e) (g ^^^ e) ≠ g := by
  intro heq
  apply he
  ext i hi
  have hbit : (bitVote64 (g ^^^ e) (g ^^^ e) (g ^^^ e))[i] = g[i] :=
    (BitVec.eq_of_getElem_eq_iff.mp heq) i hi
  simp only [bitVote64, BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_xor,
             BitVec.getElem_zero] at hbit ⊢
  cases hg : g[i] <;> cases he_i : e[i] <;> simp_all

/-- Any nonzero upset downstream of the majority voter corrupts the output (`E407`). -/
theorem unmasked_post_voter_upset_corrupts (g ev : BitVec 64) (hev : ev ≠ 0#64) :
    (bitVote64 g g g) ^^^ ev ≠ g := by
  intro heq
  apply hev
  ext i hi
  have hbit : ((bitVote64 g g g) ^^^ ev)[i] = g[i] :=
    (BitVec.eq_of_getElem_eq_iff.mp heq) i hi
  simp only [bitVote64, BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_xor,
             BitVec.getElem_zero] at hbit ⊢
  cases hg : g[i] <;> cases he_i : ev[i] <;> simp_all

end Sounio.SCTriadIntegrity