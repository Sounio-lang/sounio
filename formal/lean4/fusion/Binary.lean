import Std

/-! Binary fusion of two distinct observation identities. The right observation has
weight `t`, so every unbiased pair has the form `(1-t, t)`. -/
namespace Sounio.Fusion
open Lean.Grind
variable {K : Type} [Field K]

def diffVar (a b d : K) := a + b - 2*d
def rightWeight (a b d : K) := (a-d) / diffVar a b d
def binaryVar (a b d t : K) := (1-t)^2*a + 2*(1-t)*t*d + t^2*b
def obsNorm (t : K) := (1-t)^2 + t^2

theorem weight_equation {a b d : K} (h : diffVar a b d ≠ 0) :
    rightWeight a b d * diffVar a b d = a-d := Field.div_mul_cancel h

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

/-- T4. Completing the square gives both the minimum and its exact excess variance. -/
theorem binary_minimum {a b d : K} (h : 0 < diffVar a b d) (t : K) :
    let s := rightWeight a b d
    binaryVar a b d t - binaryVar a b d s = diffVar a b d * (t-s)^2 ∧
    binaryVar a b d s ≤ binaryVar a b d t := by
  let s := rightWeight a b d
  have hs : s * diffVar a b d = a-d := weight_equation (by grind)
  have identity : binaryVar a b d t - binaryVar a b d s = diffVar a b d * (t-s)^2 := by
    unfold binaryVar diffVar at *
    grobner
  exact ⟨identity, OrderedAdd.sub_nonneg_iff.mp
    (identity ▸ OrderedRing.mul_nonneg (Std.le_of_lt h) OrderedRing.sq_nonneg)⟩

/-- T5. With a PSD covariance and zero contrast variance, all affine pairs minimise
variance. Exactly the equal split minimises the sum of squared observation weights. -/
theorem degenerate_tie_break {a b d : K}
    (psd : ∀ x y : K, 0 ≤ a*x^2 + 2*d*x*y + b*y^2) (h : diffVar a b d = 0) (t : K) :
    binaryVar a b d t = a ∧
    ((∀ u : K, obsNorm t ≤ obsNorm u) ↔ t = 1/2) := by
  unfold diffVar at h
  have hd : d = a := by
    apply Classical.byContradiction
    intro hn
    have hn' : 2*(d-a) ≠ 0 := by grind
    let u := (-a-1)/(2*(d-a))
    have hu : u*(2*(d-a)) = -a-1 := Field.div_mul_cancel hn'
    have hp := psd (1-u) u
    have he : a*(1-u)^2 + 2*d*(1-u)*u + b*u^2 = -1 := by grobner
    grind
  have two : (2 : K) ≠ 0 := by grind
  have half : (1/2 : K)*2 = 1 := Field.div_mul_cancel two
  have gap (u : K) : obsNorm u - obsNorm (1/2 : K) = 2*(u-1/2)^2 := by
    unfold obsNorm
    grobner
  constructor
  · unfold binaryVar
    grobner
  · constructor
    · intro hm
      have upper := hm (1/2)
      have lower := OrderedRing.sq_nonneg (a := t-1/2)
      have z : 2*(t-1/2)^2 = 0 := by
        apply Std.le_antisymm
        · rw [← gap]
          grind only
        · exact OrderedRing.mul_nonneg (by grind) lower
      have zero := (Field.of_mul_eq_zero z).resolve_left two
      have := Field.of_pow_eq_zero _ 2 zero
      grind
    · rintro rfl u
      apply OrderedAdd.sub_nonneg_iff.mp
      rw [gap]
      exact OrderedRing.mul_nonneg (by grind) OrderedRing.sq_nonneg

#print axioms binary_minimum
#print axioms degenerate_tie_break
end Sounio.Fusion
