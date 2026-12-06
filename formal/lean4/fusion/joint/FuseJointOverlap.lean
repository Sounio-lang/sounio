import FuseJoint

/-! Gaussian information for two private readings and one common reading.
Conditional independence here is conditional on the common reading *and*
the unknown common mean. In the nonsingular Gaussian this is exactly a zero
private/private entry of the precision. Marginalizing a private coordinate
removes its completed square; the Gaussian integral contributes a factor
independent of the mean. All information below is likelihood information. -/
namespace Fusion.Joint
open Matrix
open scoped Matrix

/-- Order: private A, private B, common C. -/
def separatorPrecision (p q u v r : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  fun i => ![![p,0,u], ![0,q,v], ![u,v,r]] i

/-- The precision and linear information coefficient of a common-mean
Gaussian likelihood with two observed readings and a symmetric precision. -/
private def twoInfo (p u r a c : ℝ) : ℝ × ℝ :=
  (p + 2*u + r, (p+u)*a + (u+r)*c)

private def commonInfo (r c : ℝ) : ℝ × ℝ := (r, r*c)

/-- Eliminate either or both private residuals. The right hand side explicitly
exhibits the two separate Gaussian factors and the marginal precision of C. -/
theorem separator_squares {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (u v r x y z : ℝ) :
    let P := separatorPrecision p q u v r
    let e := ![x,y,z]
    e ⬝ᵥ (P *ᵥ e) =
      p*(x + u/p*z)^2 + q*(y + v/q*z)^2 + (r-u^2/p-v^2/q)*z^2 ∧
    e ⬝ᵥ (P *ᵥ e) =
      q*(y + v/q*z)^2 + (p*x^2 + 2*u*x*z + (r-v^2/q)*z^2) ∧
    e ⬝ᵥ (P *ᵥ e) =
      p*(x + u/p*z)^2 + (q*y^2 + 2*v*y*z + (r-u^2/p)*z^2) := by
  dsimp
  simp [separatorPrecision, mulVec, dotProduct, Fin.sum_univ_three]
  constructor
  · field_simp [hp.ne', hq.ne']; ring
  constructor <;> field_simp [hp.ne', hq.ne'] <;> ring

/-- The actual child marginals, embedded in common-mean information form.
The declaration identifies the common coordinate subtracted by the rewrite. -/
structure OverlapDeclaration where
  commonReading : Fin 3
  corrected : ℝ × ℝ

noncomputable def correctOverlap (p q u v r a b c : ℝ) : OverlapDeclaration :=
  let A := twoInfo p u (r-v^2/q) a c
  let B := twoInfo q v (r-u^2/p) b c
  let C := commonInfo (r-u^2/p-v^2/q) c
  ⟨2, A+B-C⟩

/-- Precision, score, estimate and variance coincide with the flat GLS. -/
theorem chong_mori {S : Matrix (Fin 3) (Fin 3) ℝ} (hs : S.PosDef)
    {p q u v r : ℝ} (ci : S⁻¹ = separatorPrecision p q u v r) (a b c : ℝ) :
    let msg := correctOverlap p q u v r a b c
    let z := ![a,b,c]
    msg.commonReading = 2 ∧ msg.corrected.1 = info S ∧
      msg.corrected.2 = (S⁻¹ *ᵥ 1) ⬝ᵥ z ∧
      msg.corrected.2 / msg.corrected.1 = weights S ⬝ᵥ z ∧
      msg.corrected.1⁻¹ = variance S (weights S) := by
  let msg := correctOverlap p q u v r a b c
  let z := ![a,b,c]
  have hI : msg.corrected.1 = info S := by
    simp [msg, correctOverlap, twoInfo, commonInfo, info, ci, separatorPrecision,
      dotProduct, mulVec, Fin.sum_univ_three]
    ring
  have hη : msg.corrected.2 = (S⁻¹ *ᵥ 1) ⬝ᵥ z := by
    simp [msg, correctOverlap, twoInfo, commonInfo, ci, separatorPrecision, z,
      dotProduct, mulVec, Fin.sum_univ_three]
    ring
  refine ⟨rfl, hI, hη, ?_, ?_⟩
  · change msg.corrected.2 / msg.corrected.1 = weights S ⬝ᵥ z
    rw [hI, hη, weights, smul_dotProduct, smul_eq_mul, div_eq_inv_mul]
  · exact hI ▸ (joint_variance hs).symm

/-! Arbitrary finite private and common blocks. The covariance hypothesis is
given in innovation-precision form. C is measured directly, and the private
residuals A−L·C and B−M·C have independent Gaussian noises given the mean.
The readout maps below select the actual common and private coordinates. -/
section Blocks
variable {C A B : Type*} [Fintype C] [Fintype A] [Fintype B]
  [DecidableEq C] [DecidableEq A] [DecidableEq B]
abbrev Obs (C A B : Type*) := C ⊕ (A ⊕ B)

private def select {J I : Type*} [DecidableEq I] (f : J → I) : Matrix J I ℝ :=
  fun i j => if f i = j then 1 else 0

/-- Precisions of the common Gaussian and the two conditional innovations. -/
structure GaussianBlocks (C A B : Type*) [Fintype C] [Fintype A] [Fintype B] where
  pc : Matrix C C ℝ
  pa : Matrix A A ℝ
  pb : Matrix B B ℝ
  commonSPD : pc.PosDef
  leftSPD : pa.PosDef
  rightSPD : pb.PosDef
  leftRegression : Matrix A C ℝ
  rightRegression : Matrix B C ℝ

def readC : Matrix C (Obs C A B) ℝ := select Sum.inl
def readA : Matrix A (Obs C A B) ℝ := select (Sum.inr ∘ Sum.inl)
def readB : Matrix B (Obs C A B) ℝ := select (Sum.inr ∘ Sum.inr)

noncomputable def resA (m : GaussianBlocks C A B) :=
  (readA : Matrix A (Obs C A B) ℝ) - m.leftRegression * readC
noncomputable def resB (m : GaussianBlocks C A B) :=
  (readB : Matrix B (Obs C A B) ℝ) - m.rightRegression * readC

private noncomputable def pull {J I : Type*} [Fintype J]
    (E : Matrix J I ℝ) (P : Matrix J J ℝ) := Eᵀ * P * E

/-- Precision of the stacked observations under the Gaussian conditional
independence model. This is the pullback of the block-diagonal innovation precision. -/
noncomputable def innovationPrecision (m : GaussianBlocks C A B) : Matrix (Obs C A B) (Obs C A B) ℝ :=
  pull readC m.pc + pull (resA m) m.pa + pull (resB m) m.pb

noncomputable def natural {J I : Type*} [Fintype J] [Fintype I]
    (E : Matrix J I ℝ) (P : Matrix J J ℝ) (z : I → ℝ) : ℝ × ℝ :=
  let d := E *ᵥ 1
  (d ⬝ᵥ (P *ᵥ d), (P *ᵥ d) ⬝ᵥ (E *ᵥ z))

private theorem pull_score {J I : Type*} [Fintype J] [Fintype I]
    (E : Matrix J I ℝ) (P : Matrix J J ℝ) (z : I → ℝ) :
    ((pull E P) *ᵥ 1) ⬝ᵥ z = (P *ᵥ (E *ᵥ 1)) ⬝ᵥ (E *ᵥ z) := by
  simp only [pull, ← mulVec_mulVec]
  rw [dotProduct_comm _ z, dotProduct_transpose_mulVec]

/-- The marginal messages contain the common factor and exactly one private
conditional likelihood. Integrating the omitted conditional density gives one. -/
theorem chong_mori_blocks [Nonempty (Obs C A B)] {S : Matrix (Obs C A B) (Obs C A B) ℝ}
    (hs : S.PosDef) (m : GaussianBlocks C A B) (ci : S⁻¹ = innovationPrecision m)
    (z : Obs C A B → ℝ) :
    let c := natural readC m.pc z
    let a := c + natural (resA m) m.pa z
    let b := c + natural (resB m) m.pb z
    let corrected := a + b - c
    corrected.1 = info S ∧ corrected.2 = (S⁻¹ *ᵥ 1) ⬝ᵥ z ∧
      corrected.2 / corrected.1 = weights S ⬝ᵥ z ∧ corrected.1⁻¹ = variance S (weights S) := by
  dsimp only
  let c := natural readC m.pc z
  let a := natural (resA m) m.pa z
  let b := natural (resB m) m.pb z
  let msg := (c+a)+(c+b)-c
  have hI : msg.1 = info S := by
    unfold info
    rw [ci, dotProduct_comm]
    simp only [innovationPrecision, add_mulVec, add_dotProduct, pull_score,
      msg, a, b, c, natural, Prod.fst_sub, Prod.fst_add]
    rw [dotProduct_comm (m.pc *ᵥ _), dotProduct_comm (m.pa *ᵥ _), dotProduct_comm (m.pb *ᵥ _)]
    ring
  have hη : msg.2 = (S⁻¹ *ᵥ 1) ⬝ᵥ z := by
    rw [ci]
    simp only [innovationPrecision, add_mulVec, add_dotProduct, pull_score,
      msg, a, b, c, natural, Prod.snd_sub, Prod.snd_add]
    ring
  refine ⟨hI, hη, ?_, ?_⟩
  · change msg.2 / msg.1 = weights S ⬝ᵥ z
    rw [hI, hη, weights, smul_dotProduct, smul_eq_mul, div_eq_inv_mul]
  · exact hI ▸ (joint_variance hs).symm
end Blocks

#print axioms chong_mori_blocks
#print axioms separator_squares
#print axioms chong_mori
end Fusion.Joint
