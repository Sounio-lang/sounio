import FuseJoint

/-! ADR-039 (`ζ`): Numerical Discretization as a Correlated Rank-1 Epistemic Source.

Models deterministic ODE / PCE discretization error `σ_h` (shared across all simulated
trajectory times `t_1, ..., t_m`) as a rank-1 covariance term added to statistical
wet-lab covariance `S`:

  `numCov S σh = S + (σh^2) • (1 ⊗ 1)`.

Key theorems:
  1. `numCov_variance_unbiased`: For ANY unbiased estimator `x` (`1 ⬝ᵥ x = 1`),
     total MSE decomposes cleanly as `variance S x + σh^2`.
  2. `numCov_variance_floor`: Increasing laboratory sample size (`(info S)⁻¹ -> 0`)
     can NEVER eliminate the shared numerical floor `σh^2`.
  3. `numCov_optimal_at_lab_weights`: Adding a rank-1 numerical defect leaves the global
     BLUE weights `weights S` invariant (`S` and `numCov S σh` share optimal linear weights). -/

namespace Fusion.Joint
open Matrix
open scoped Matrix

section Numerical

variable {ι : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι]

/-- Rank-1 all-ones covariance kernel representing +1 correlation across trajectory times. -/
def onesRank1 (ι : Type*) : Matrix ι ι ℝ := fun _ _ => 1

/-- Total covariance matrix combining statistical covariance `S` and numerical defect `σh`. -/
def numCov (S : Matrix ι ι ℝ) (σh : ℝ) : Matrix ι ι ℝ :=
  S + (σh ^ 2) • onesRank1 ι

omit [DecidableEq ι] [Nonempty ι] in
theorem onesRank1_mulVec (x : ι → ℝ) :
    onesRank1 ι *ᵥ x = (1 ⬝ᵥ x) • (1 : ι → ℝ) := by
  ext i
  simp [onesRank1, mulVec, dotProduct]

omit [DecidableEq ι] [Nonempty ι] in
theorem numCov_variance_unbiased (S : Matrix ι ι ℝ) (σh : ℝ) {x : ι → ℝ} (hx : unbiased x) :
    variance (numCov S σh) x = variance S x + σh ^ 2 := by
  unfold variance numCov
  rw [Matrix.add_mulVec, Matrix.smul_mulVec, onesRank1_mulVec, hx, one_smul]
  rw [dotProduct_add, dotProduct_smul, smul_eq_mul, dotProduct_comm x 1, hx, mul_one]

theorem numCov_variance_floor {S : Matrix ι ι ℝ} (h : S.PosDef) (σh : ℝ)
    {x : ι → ℝ} (hx : unbiased x) :
    (info S)⁻¹ + σh ^ 2 ≤ variance (numCov S σh) x := by
  rw [numCov_variance_unbiased S σh hx]
  linarith [(joint_optimal h hx).1]

theorem numCov_optimal_at_lab_weights {S : Matrix ι ι ℝ} (h : S.PosDef) (σh : ℝ)
    (x : ι → ℝ) (hx : unbiased x) :
    variance (numCov S σh) (weights S) ≤ variance (numCov S σh) x := by
  rw [numCov_variance_unbiased S σh (joint_unbiased h), numCov_variance_unbiased S σh hx,
    joint_variance h]
  linarith [(joint_optimal h hx).1]

#print axioms onesRank1_mulVec
#print axioms numCov_variance_unbiased
#print axioms numCov_variance_floor
#print axioms numCov_optimal_at_lab_weights

end Numerical
end Fusion.Joint
