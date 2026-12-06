import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum

/-! ADR-034. A joint node retains its indexed observations. Evaluating a block
to one scalar restricts the remaining feasible weights to the column space of
the block summaries, even when the next node carries their full covariance. -/
namespace Fusion.Joint
open Matrix
open scoped Matrix

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι]
  [Fintype κ] [DecidableEq κ] [Nonempty κ]

noncomputable def info (S : Matrix ι ι ℝ) : ℝ := 1 ⬝ᵥ (S⁻¹ *ᵥ 1)
noncomputable def weights (S : Matrix ι ι ℝ) : ι → ℝ := (info S)⁻¹ • (S⁻¹ *ᵥ 1)
def variance (S : Matrix ι ι ℝ) (x : ι → ℝ) : ℝ := x ⬝ᵥ (S *ᵥ x)
def unbiased (x : ι → ℝ) : Prop := 1 ⬝ᵥ x = 1

variable {S : Matrix ι ι ℝ}

theorem info_pos (h : S.PosDef) : 0 < info S := by
  simpa [info] using h.inv.dotProduct_mulVec_pos (x := (1 : ι → ℝ)) one_ne_zero

theorem joint_unbiased (h : S.PosDef) : unbiased (weights S) := by
  unfold unbiased weights
  rw [dotProduct_smul, smul_eq_mul]
  exact inv_mul_cancel₀ (info_pos h).ne'

omit [Nonempty ι] in
theorem joint_normal (h : S.PosDef) : S *ᵥ weights S = (info S)⁻¹ • 1 := by
  rw [weights, mulVec_smul, mulVec_mulVec, mul_nonsing_inv _ (S.isUnit_iff_isUnit_det.mp h.isUnit),
    one_mulVec]

omit [Nonempty ι] in
private theorem normal_cross (h : S.PosDef) {x : ι → ℝ} (hx : unbiased x) :
    x ⬝ᵥ (S *ᵥ weights S) = (info S)⁻¹ := by
  rw [joint_normal h, dotProduct_smul, dotProduct_comm x, hx, smul_eq_mul, mul_one]

theorem joint_variance (h : S.PosDef) : variance S (weights S) = (info S)⁻¹ :=
  normal_cross h (joint_unbiased h)

/-- The excess variance is exactly the squared displacement in the covariance metric. -/
theorem excess_variance (h : S.PosDef) {x : ι → ℝ} (hx : unbiased x) :
    variance S (x - weights S) = variance S x - (info S)⁻¹ := by
  have symmCross := dotProduct_transpose_mulVec S (weights S) x
  have ht : Sᵀ = S := by simpa only [Matrix.IsHermitian, conjTranspose_eq_transpose_of_trivial] using h.isHermitian
  rw [ht] at symmCross
  simp only [variance, mulVec_sub, sub_dotProduct, dotProduct_sub,
    symmCross, normal_cross h hx, normal_cross h (joint_unbiased h)]
  ring

theorem joint_strict (h : S.PosDef) {x : ι → ℝ} (hx : unbiased x) (hne : x ≠ weights S) :
    (info S)⁻¹ < variance S x := by
  have hp : 0 < variance S (x - weights S) := by
    simpa [variance] using h.dotProduct_mulVec_pos (sub_ne_zero.mpr hne)
  exact sub_pos.mp ((excess_variance h hx) ▸ hp)

theorem joint_optimal (h : S.PosDef) {x : ι → ℝ} (hx : unbiased x) :
    (info S)⁻¹ ≤ variance S x ∧ (variance S x = (info S)⁻¹ ↔ x = weights S) := by
  by_cases he : x = weights S
  · simp [he, joint_variance h]
  · have hs := joint_strict h hx he
    exact ⟨hs.le, iff_of_false hs.ne' he⟩

theorem eq_weights_of_normal (h : S.PosDef) {x : ι → ℝ} (hx : unbiased x)
    {v : ℝ} (hn : S *ᵥ x = v • 1) : x = weights S := by
  have he := congrArg (fun y => S⁻¹ *ᵥ y) hn
  simp only [mulVec_mulVec, nonsing_inv_mul _ (S.isUnit_iff_isUnit_det.mp h.isUnit),
    one_mulVec, mulVec_smul] at he
  rw [he] at hx ⊢
  change 1 ⬝ᵥ (v • (S⁻¹ *ᵥ 1)) = 1 at hx
  rw [dotProduct_smul, smul_eq_mul] at hx
  change v * info S = 1 at hx
  have hv : v = 1 / info S := (eq_div_iff (info_pos h).ne').2 hx
  rw [one_div] at hv
  rw [hv]
  rfl

omit [Nonempty ι] [Nonempty κ] in
/-- Reindexing includes swapping children, reassociating a disjoint sum and
flattening a partition via the equivalence from its dependent sum of leaves. -/
theorem joint_reindex (S : Matrix ι ι ℝ) (e : κ ≃ ι) :
    weights (S.submatrix e e) = weights S ∘ e := by
  have hd : (S.submatrix e e)⁻¹ *ᵥ 1 = (S⁻¹ *ᵥ 1) ∘ e := by
    rw [inv_submatrix_equiv, submatrix_mulVec_equiv]
    rfl
  have hi : info (S.submatrix e e) = info S := by
    unfold info
    rw [hd]
    exact comp_equiv_dotProduct_comp_equiv (1 : ι → ℝ) _ e
  unfold weights
  rw [hd, hi]
  rfl

omit [Nonempty ι] [Nonempty κ] in
/-- Group by an arbitrary partition label, retaining the individual leaves. -/
theorem joint_partition (S : Matrix ι ι ℝ) (label : ι → κ) :
    let e := Equiv.sigmaFiberEquiv label
    weights (S.submatrix e e) = weights S ∘ e := joint_reindex S _

omit [Nonempty ι] [Nonempty κ] in
theorem joint_comm (S : Matrix (κ ⊕ ι) (κ ⊕ ι) ℝ) :
    let e := Equiv.sumComm ι κ
    weights (S.submatrix e e) = weights S ∘ e := joint_reindex S _

omit [Nonempty ι] [Nonempty κ] in
theorem joint_assoc {ν : Type*} [Fintype ν] [DecidableEq ν]
    (S : Matrix (ι ⊕ (κ ⊕ ν)) (ι ⊕ (κ ⊕ ν)) ℝ) :
    let e := Equiv.sumAssoc ι κ ν
    weights (S.submatrix e e) = weights S ∘ e := joint_reindex S _

/-- B's columns contain the observation weights of each scalar summary.
The second-stage covariance includes all cross-covariances. -/
theorem scalar_regroup_iff (h : S.PosDef) (B : Matrix ι κ ℝ)
    (hn : Bᵀ *ᵥ 1 = 1) (hi : Function.Injective B.mulVec) :
    B *ᵥ weights (Bᵀ * S * B) = weights S ↔ ∃ z, B *ᵥ z = weights S := by
  constructor
  · exact fun he => ⟨_, he⟩
  rintro ⟨z, hz⟩
  let C := Bᵀ * S * B
  have hc : C.PosDef := by
    simpa [C, conjTranspose_eq_transpose_of_trivial] using h.conjTranspose_mul_mul_same hi
  have liftMass (y : κ → ℝ) : (1 : κ → ℝ) ⬝ᵥ y = (1 : ι → ℝ) ⬝ᵥ (B *ᵥ y) := by
    simpa [hn, dotProduct_comm] using dotProduct_transpose_mulVec B y (1 : ι → ℝ)
  have liftVar (y : κ → ℝ) : variance C y = variance S (B *ᵥ y) := by
    simp only [variance, C, ← mulVec_mulVec]
    rw [dotProduct_transpose_mulVec, dotProduct_comm]
  have uz : unbiased z := (liftMass z).trans (hz ▸ joint_unbiased h)
  have uw : unbiased (B *ᵥ weights C) := (liftMass _).symm.trans (joint_unbiased hc)
  apply ((joint_optimal h uw).2).mp
  apply le_antisymm _ (joint_optimal h uw).1
  rw [← liftVar, joint_variance hc, ← joint_variance h, ← hz, ← liftVar]
  exact (joint_optimal hc uz).1

#print axioms info_pos
#print axioms joint_unbiased
#print axioms joint_normal
#print axioms joint_variance
#print axioms excess_variance
#print axioms joint_strict
#print axioms joint_optimal
#print axioms eq_weights_of_normal
#print axioms joint_reindex
#print axioms joint_partition
#print axioms joint_comm
#print axioms joint_assoc
#print axioms scalar_regroup_iff

end Fusion.Joint
