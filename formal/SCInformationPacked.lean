import Init

namespace Sounio.SCInformationPacked

abbrev W := BitVec 64
def mask (d : Nat) : W := BitVec.ofNat 64 (2^d - 1)
def offset (off : W) := (off &&& 63).toNat
def rest (off : W) := ((off &&& 63) ^^^ 63).toNat

-- Keep the two shifts in the generated order. Neither count reaches 64.
def put (d : Nat) (lo hi off tag : W) : W × W :=
  let m := mask d
  ((lo &&& ((m <<< offset off) ^^^ BitVec.allOnes 64)) ||| ((tag &&& m) <<< offset off),
   (hi &&& (((m >>> 1) >>> rest off) ^^^ BitVec.allOnes 64)) |||
     (((tag &&& m) >>> 1) >>> rest off))

def read (d : Nat) (lo hi off : W) : W :=
  ((lo >>> offset off) ||| ((hi <<< 1) <<< rest off)) &&& mask d

theorem counts (off : W) : offset off < 64 ∧ 1 + rest off = 64 - offset off := by
  have h : ∀ i : Fin 64, 1 + (i.val ^^^ 63) = 64 - i.val := by decide
  have b : offset off < 64 := by
    unfold offset
    rw [BitVec.toNat_and]
    change off.toNat &&& (2^6 - 1) < 2^6
    rw [Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_lt _ (by decide)
  refine ⟨b, ?_⟩
  unfold rest
  rw [BitVec.toNat_xor]
  exact h ⟨_, b⟩

theorem roundtrip (d : Nat) (lo hi off tag : W) :
    read d (put d lo hi off tag).1 (put d lo hi off tag).2 off = tag &&& mask d := by
  obtain ⟨ho, hr⟩ := counts off
  simp only [read, put, BitVec.xor_allOnes, ← BitVec.shiftLeft_add, ← BitVec.shiftRight_add, hr]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi'
  by_cases h : offset off + i < 64
  · have a : i < 64 - offset off := by omega
    simp [h, a, hi']
    grind
  · have a : ¬ i < 64 - offset off := by omega
    have b : 64 - offset off + (i - (64 - offset off)) = i := by omega
    rw [BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_ushiftRight,
        BitVec.getLsbD_of_ge _ _ (by omega)]
    simp [a, b, hi']
    grind

theorem recovery (d : Nat) (hd : d ≤ 64) (lo hi off tag : W) (fit : tag.toNat < 2^d) :
    read d (put d lo hi off tag).1 (put d lo hi off tag).2 off = tag := by
  rw [roundtrip]
  apply BitVec.eq_of_toNat_eq
  have h : 2^d - 1 < 2^64 := by
    have : 2^d ≤ (2:Nat)^64 := Nat.pow_le_pow_right (by decide) hd
    omega
  rw [BitVec.toNat_and, mask, BitVec.toNat_ofNat, Nat.mod_eq_of_lt h,
      Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt fit]

private theorem keep (x t m : W) :
    ((x &&& ~~~m) ||| (t &&& m)) &&& ~~~m = x &&& ~~~m := by
  apply BitVec.eq_of_getLsbD_eq
  intro i h
  simp [h]
  grind

theorem frame (d : Nat) (lo hi off tag : W) :
    let a := mask d <<< offset off
    let b := mask d >>> (64 - offset off)
    (put d lo hi off tag).1 &&& ~~~a = lo &&& ~~~a ∧
    (put d lo hi off tag).2 &&& ~~~b = hi &&& ~~~b := by
  simp only [put, BitVec.xor_allOnes, ← BitVec.shiftRight_add, (counts off).2,
    BitVec.shiftLeft_and_distrib, BitVec.ushiftRight_and_distrib]
  exact ⟨keep _ _ _, keep _ _ _⟩

end Sounio.SCInformationPacked
