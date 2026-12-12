import FuseJoint
import FuseJointExamples

/-! ADR-038 (α × γ): Post-Selection Inference and Block-Summary Sufficiency.
Unifies Lee, Sun, Sun & Taylor (2016) polyhedral conditioning with ADR-034
(`FuseJoint.lean`):
  1. For any SPD covariance `S`, the Lee-Taylor regression vector `c = S w / (wᵀ S w)`
     at global GLS weights `w = weights S` is identically the all-ones vector `1`.
  2. Therefore `w = weights S` has zero covariance with every shift-invariant
     contrast `f` (`1 ⬝ᵥ f = 0`), and `weights S` is the UNIQUE unbiased
     linear estimator with this QC-selection immunity property.
  3. Block reduction `Bᵀ y` preserves both optimal GLS and exact Lee-Taylor
     polyhedral selection `F y ≤ g` iff `col([weights S | Fᵀ]) ⊆ col(B)`.
  4. Witness on `adrCov` (`U, U+V+T, V`): global BLUE `(2/3, -1/3, 2/3)` is
     orthogonal to `qcContrast = ![1, -1, 0]` (`cov = 0`), whereas sequential
     scalar reduction `(1/2, 0, 1/2)` fails column-space sufficiency and gives
     nonzero bias coupling `qcContrast ⬝ᵥ (adrCov *ᵥ l) = -1/2`. -/

namespace Fusion.Joint
open Matrix
open scoped Matrix

section Selective

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι]
  [Fintype κ] [DecidableEq κ] [Nonempty κ]
variable {S : Matrix ι ι ℝ}

omit [Nonempty κ] in
/-- For every SPD covariance `S`, the Lee-Taylor nuisance direction `(S w) / (wᵀ S w)`
    at global GLS weights `w = weights S` equals `1`. -/
theorem gls_lee_taylor_direction (h : S.PosDef) :
    (variance S (weights S))⁻¹ • (S *ᵥ weights S) = (1 : ι → ℝ) := by
  rw [joint_variance h, inv_inv, joint_normal h, smul_smul,
    mul_inv_cancel₀ (info_pos h).ne', one_smul]

omit [Nonempty κ] in
/-- Lee-Taylor ancillary projection covariance term vanishes on shift-invariant cuts. -/
theorem gls_ancillary_cov_zero (h : S.PosDef) (f : ι → ℝ) :
    f ⬝ᵥ (S *ᵥ weights S) - (1 ⬝ᵥ f) * variance S (weights S) = 0 := by
  rw [joint_normal h, joint_variance h, dotProduct_smul, dotProduct_comm f, smul_eq_mul]
  ring

omit [Nonempty κ] in
/-- Uniqueness theorem (`α × γ`): an unbiased linear estimator `x` is immune to
    every shift-invariant QC contrast (`1 ⬝ᵥ f = 0`) if and only if `x = weights S`. -/
theorem contrast_orthogonality_iff_weights (h : S.PosDef) {x : ι → ℝ} (hx : unbiased x) :
    (∀ f : ι → ℝ, 1 ⬝ᵥ f = 0 → f ⬝ᵥ (S *ᵥ x) = 0) ↔ x = weights S := by
  constructor
  · intro horth
    let i₀ : ι := Classical.arbitrary ι
    have hconst : ∀ i : ι, (S *ᵥ x) i = (S *ᵥ x) i₀ := by
      intro i
      let f : ι → ℝ := fun j => (if j = i then 1 else 0) - (if j = i₀ then 1 else 0)
      have hf1 : (1 : ι → ℝ) ⬝ᵥ f = 0 := by
        simp [f, dotProduct, Finset.sum_sub_distrib]
      have hfx : f ⬝ᵥ (S *ᵥ x) = 0 := horth f hf1
      have hcalc : f ⬝ᵥ (S *ᵥ x) = (S *ᵥ x) i - (S *ᵥ x) i₀ := by
        simp [f, dotProduct, sub_mul, Finset.sum_sub_distrib]
      linarith
    have hnorm : S *ᵥ x = ((S *ᵥ x) i₀) • (1 : ι → ℝ) := by
      ext i
      simp [hconst i]
    exact eq_weights_of_normal h hx hnorm
  · intro heq f hf
    subst heq
    have hz := gls_ancillary_cov_zero h f
    have h1f : (1 : ι → ℝ) ⬝ᵥ f = 0 := hf
    rw [h1f, zero_mul, sub_zero] at hz
    exact hz

/-- Post-selection block-summary regrouping characterization (`selective_regroup_iff`):
    a compressed sketch `Bᵀ *ᵥ y` suffices for BOTH global optimal GLS weights AND
    every polyhedral selection boundary row `F j` iff `weights S` and all `F j` lie in `col(B)`. -/
theorem selective_regroup_iff (h : S.PosDef) (B : Matrix ι κ ℝ)
    (hn : Bᵀ *ᵥ 1 = 1) (hi : Function.Injective B.mulVec)
    {μ : Type*} (F : μ → ι → ℝ) :
    (B *ᵥ weights (Bᵀ * S * B) = weights S ∧ ∀ j : μ, ∃ u : κ → ℝ, B *ᵥ u = F j) ↔
    ((∃ z : κ → ℝ, B *ᵥ z = weights S) ∧ ∀ j : μ, ∃ u : κ → ℝ, B *ᵥ u = F j) := by
  constructor
  · rintro ⟨hreg, hF⟩
    exact ⟨⟨weights (Bᵀ * S * B), hreg⟩, hF⟩
  · rintro ⟨hz, hF⟩
    exact ⟨(scalar_regroup_iff h B hn hi).2 hz, hF⟩

omit [Nonempty ι] [Nonempty κ] [DecidableEq ι] [DecidableEq κ] in
/-- Whenever `B *ᵥ z = weights S` and `B *ᵥ u = f`, BOTH the global GLS estimate and
    the exact Lee-Taylor ancillary residual `f ⬝ᵥ (y - (weights S ⬝ᵥ y) • 1)` are
    recoverable strictly from the reduced block summary `Bᵀ *ᵥ y`. -/
theorem selective_truncation_from_summary (B : Matrix ι κ ℝ)
    {z u : κ → ℝ} {f w : ι → ℝ} (hw : B *ᵥ z = w) (hf : B *ᵥ u = f) (y : ι → ℝ) :
    w ⬝ᵥ y = z ⬝ᵥ (Bᵀ *ᵥ y) ∧
    f ⬝ᵥ (y - (w ⬝ᵥ y) • (1 : ι → ℝ)) = u ⬝ᵥ (Bᵀ *ᵥ y) - (z ⬝ᵥ (Bᵀ *ᵥ y)) * (f ⬝ᵥ 1) := by
  have hwy : w ⬝ᵥ y = z ⬝ᵥ (Bᵀ *ᵥ y) := by
    rw [← hw, dotProduct_mulVec]
    simp [vecMul_transpose, dotProduct_comm]
  have hfy : f ⬝ᵥ y = u ⬝ᵥ (Bᵀ *ᵥ y) := by
    rw [← hf, dotProduct_mulVec]
    simp [vecMul_transpose, dotProduct_comm]
  refine ⟨hwy, ?_⟩
  rw [dotProduct_sub, dotProduct_smul, smul_eq_mul, hfy, hwy, dotProduct_comm f 1]

end Selective

/-- Shift-invariant QC contrast on `adrCov`: `y₀ - y₁`. -/
def qcContrast : Fin 3 → ℝ := ![1, -1, 0]

/-- Contrast-orthogonality witness on `adrCov`:
    global GLS `(2/3, -1/3, 2/3)` has zero covariance with `qcContrast`, whereas
    sequential scalar fusion `(1/2, 0, 1/2)` fails column-space sufficiency and
    incurs nonzero QC bias coupling `-1/2`. -/
theorem adrCov_qc_contrast_witness :
    (1 : Fin 3 → ℝ) ⬝ᵥ qcContrast = 0 ∧
    qcContrast ⬝ᵥ (adrCov *ᵥ weights adrCov) = 0 ∧
    qcContrast ⬝ᵥ (adrCov *ᵥ seq adrCov (seq adrCov ![1, 0, 0] ![0, 1, 0]) ![0, 0, 1]) = -(1 / 2 : ℝ) := by
  have hflat := adr_flat_and_scalar
  rcases hflat with ⟨hw, hl, _hr, _hvw, _hvl⟩
  refine ⟨?_, ?_, ?_⟩
  · simp [qcContrast, dotProduct, Fin.sum_univ_three]
  · rw [hw]
    simp [qcContrast, adrCov, mulVec, dotProduct, Fin.sum_univ_three]
    norm_num
  · rw [hl]
    simp [qcContrast, adrCov, mulVec, dotProduct, Fin.sum_univ_three]

#print axioms gls_lee_taylor_direction
#print axioms gls_ancillary_cov_zero
#print axioms contrast_orthogonality_iff_weights
#print axioms selective_regroup_iff
#print axioms selective_truncation_from_summary
#print axioms adrCov_qc_contrast_witness

end Fusion.Joint
