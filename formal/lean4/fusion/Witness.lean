import fusion.Reassociation

/-! The exceptional agreement branch in ADR-034, evaluated over exact rationals. -/
namespace Sounio.Fusion
open Lean.Grind

def witness : Cov Rat := ⟨1,3,1,1,0,1⟩

theorem witness_posDef : witness.PosDef := by
  intro v hv
  have id : witness.variance v = (v.x+v.y)^2 + v.y^2 + (v.z+v.y)^2 := by
    unfold Cov.variance Cov.act witness
    grobner
  rw [id]
  have ha := OrderedRing.sq_nonneg (a := v.x+v.y)
  have hb := OrderedRing.sq_nonneg (a := v.y)
  have hc := OrderedRing.sq_nonneg (a := v.z+v.y)
  apply Classical.byContradiction
  intro hn
  have a : (v.x+v.y)^2 = 0 := by grind only
  have b : v.y^2 = 0 := by grind only
  have c : (v.z+v.y)^2 = 0 := by grind only
  have := Field.of_pow_eq_zero _ 2 a
  have := Field.of_pow_eq_zero _ 2 b
  have := Field.of_pow_eq_zero _ 2 c
  grind only

/-- T3. The same nonoptimal vector comes from both trees, with signed nonzero
residuals. All inverse and binary denominators are admissible. -/
theorem witness_agreement_without_gls :
    witness.regular ∧ witness.reverse.regular ∧ witness.det ≠ 0 ∧ witness.invOnes.sum ≠ 0 ∧
    witness.leftTree = ⟨1/2,0,1/2⟩ ∧ witness.rightTree = ⟨1/2,0,1/2⟩ ∧
    witness.joint = ⟨2/3,-1/3,2/3⟩ ∧
    witness.variance witness.leftTree = 1/2 ∧ witness.variance witness.rightTree = 1/2 ∧
    witness.variance witness.joint = 1/3 ∧
    witness.L = -2 ∧ witness.R = 2 ∧
    witness.leftTree ≠ witness.joint ∧ witness.rightTree ≠ witness.joint := by
  unfold Cov.regular
  decide +kernel

#print axioms witness_posDef
#print axioms witness_agreement_without_gls
end Sounio.Fusion
