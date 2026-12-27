import Init

/-! HR11.1 checks the classification of a normalized word expression.
The reduction from an NV2 instruction slice to coefficients is tested separately. -/
namespace Sounio.SCWordInformation
abbrev W := BitVec 64

theorem affine_keep (a inv : W) (h : inv * a = 1) (k : W) :
    Function.Injective (fun x => a * x + k) := by
  intro x y e
  have f := congrArg (fun z : W => inv * (z - k)) e
  simpa [BitVec.add_sub_cancel, ← BitVec.mul_assoc, h] using f

theorem affine_loss (a d : W) (hd : d ≠ 0) (h : a * d = 0) (k : W) :
    ¬ Function.Injective (fun x => a * x + k) := by
  intro inj
  apply hd
  apply inj
  simp [h]

theorem affine_side (a b : W) (hb : b ≠ 0) (k : W) :
    ∃ x y u v : W, x ≠ y ∧ a * x + b * u + k = a * y + b * v + k := by
  exact ⟨0, b, 0, -a, Ne.symm hb, by simp [BitVec.mul_neg, BitVec.mul_comm, ← BitVec.sub_eq_add_neg, BitVec.sub_self]⟩

theorem xor_keep (k : W) : Function.Injective (fun x : W => x ^^^ k) := by
  intro x y e
  have f := congrArg (fun z : W => z ^^^ k) e
  simpa [BitVec.xor_assoc] using f

theorem xor_loss (k : W) : ¬ Function.Injective (fun _ : W => k) := by
  intro inj
  exact (by decide : (0 : W) ≠ 1) (inj (a₁ := 0) (a₂ := 1) rfl)

theorem xor_side (k : W) :
    ∃ x y u v : W, x ≠ y ∧ x ^^^ u ^^^ k = y ^^^ v ^^^ k :=
  ⟨0, 1, 0, 1, by decide, by simp⟩

end Sounio.SCWordInformation
