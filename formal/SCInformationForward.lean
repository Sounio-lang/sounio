import SCInformationPacked

/- Sequential, fresh-frame specialization of the HR11.7 writer. -/
namespace Sounio.SCInformationForward
open SCInformationPacked

def Prefix (p : W) (o : Nat) : Prop :=
  ∀ i, o ≤ i → p.getLsbD i = false

theorem empty : Prefix 0 0 := by
  intro i _
  simp

def lanes (d : Nat) (p off t : W) : W × W :=
  let tag := t &&& mask d
  (p ||| (tag <<< offset off), (tag >>> 1) >>> rest off)

theorem specialize (d : Nat) (p off t : W) (hp : Prefix p (offset off)) :
    lanes d p off t = put d p 0 off t := by
  have keep : p &&& ~~~(mask d <<< offset off) = p := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    by_cases h : offset off ≤ i
    · rw [BitVec.getLsbD_and, hp i h]
      simp
    · simp [hi, Nat.lt_of_not_ge h]
  simp only [put, BitVec.xor_allOnes, keep, lanes]
  simp

def forward (d : Nat) (p off t : W) : W :=
  if 64 ≤ offset off + d then (lanes d p off t).2 else (lanes d p off t).1

theorem invariant (d : Nat) (hd : d ≤ 64) (p off t : W) (hp : Prefix p (offset off)) :
    Prefix (forward d p off t) ((offset off + d) % 64) := by
  intro i hi
  obtain ⟨ho, hr⟩ := counts off
  unfold forward
  split
  · have h : ¬ (64 - offset off + i < d) := by omega
    simp only [lanes, ← BitVec.shiftRight_add, hr, BitVec.getLsbD_ushiftRight,
      BitVec.getLsbD_and, mask, BitVec.getLsbD_ofNat, Nat.testBit_two_pow_sub_one, h]
    simp
  · have h : ¬ i - offset off < d := by omega
    simp only [lanes, BitVec.getLsbD_or, hp i (by omega), BitVec.getLsbD_shiftLeft,
      BitVec.getLsbD_and, mask, BitVec.getLsbD_ofNat, Nat.testBit_two_pow_sub_one, h]
    simp

theorem decode (d : Nat) (p off t : W) (hp : Prefix p (offset off)) :
    SCInformationPacked.read d (lanes d p off t).1 (lanes d p off t).2 off = t &&& mask d := by
  rw [specialize d p off t hp, roundtrip]

theorem different_banks (j : Nat) : j % 2 ≠ (j + 1) % 2 := by omega

end Sounio.SCInformationForward
