import fusion.Binary

/-! Coordinate presentation of the inverse and its normalized all-ones column.
The three coordinates refer to observation identities A, B, C in that order. -/
namespace Sounio.Fusion
open Lean.Grind
variable {K : Type} [Field K]

structure Weights (K : Type) where
  x : K
  y : K
  z : K
  deriving DecidableEq

structure Cov (K : Type) where
  a : K
  b : K
  c : K
  d : K -- AB
  p : K -- AC
  q : K -- BC

namespace Weights
def sum (v : Weights K) := v.x + v.y + v.z
def divide (v : Weights K) (n : K) : Weights K := ⟨v.x/n, v.y/n, v.z/n⟩
def reverse (v : Weights K) : Weights K := ⟨v.z, v.y, v.x⟩
end Weights

namespace Cov
variable (m : Cov K)

def reverse : Cov K := ⟨m.c, m.b, m.a, m.q, m.p, m.d⟩
def act (v : Weights K) : Weights K :=
  ⟨m.a*v.x + m.d*v.y + m.p*v.z, m.d*v.x + m.b*v.y + m.q*v.z,
   m.p*v.x + m.q*v.y + m.c*v.z⟩
def variance (v : Weights K) :=
  v.x*(m.act v).x + v.y*(m.act v).y + v.z*(m.act v).z
def det := m.a*(m.b*m.c-m.q^2) - m.d*(m.d*m.c-m.p*m.q) + m.p*(m.d*m.q-m.b*m.p)
def adj : Cov K :=
  ⟨m.b*m.c-m.q^2, m.a*m.c-m.p^2, m.a*m.b-m.d^2,
   m.p*m.q-m.d*m.c, m.d*m.q-m.b*m.p, m.d*m.p-m.a*m.q⟩
def invAct (v : Weights K) := ((m.adj).act v).divide m.det
def invOnes := m.invAct ⟨1,1,1⟩
def joint := m.invOnes.divide m.invOnes.sum
def stationary (v : Weights K) :=
  (m.act v).x = (m.act v).y ∧ (m.act v).z = (m.act v).y

/-- The cofactor formula used by GLS really inverts the covariance action. -/
theorem act_invAct (v : Weights K) (h : m.det ≠ 0) : m.act (m.invAct v) = v := by
  let u := m.invAct v
  have hx : u.x*m.det = (m.adj.act v).x := Field.div_mul_cancel h
  have hy : u.y*m.det = (m.adj.act v).y := Field.div_mul_cancel h
  have hz : u.z*m.det = (m.adj.act v).z := Field.div_mul_cancel h
  have adj_id : m.act (m.adj.act v) =
      ⟨m.det*v.x, m.det*v.y, m.det*v.z⟩ := by
    unfold act adj det
    congr 1 <;> grobner
  change m.act u = v
  have scaled : m.act ⟨u.x*m.det, u.y*m.det, u.z*m.det⟩ =
      ⟨m.det*v.x, m.det*v.y, m.det*v.z⟩ := by rw [hx, hy, hz]; exact adj_id
  cases v
  unfold act at scaled ⊢
  injection scaled with ex ey ez
  congr 1 <;> grobner

theorem joint_properties (hd : m.det ≠ 0) (hn : m.invOnes.sum ≠ 0) :
    m.joint.sum = 1 ∧ m.stationary m.joint := by
  have hu := m.act_invAct (⟨1,1,1⟩ : Weights K) hd
  change m.act m.invOnes = _ at hu
  injection hu with ex ey ez
  let n := m.invOnes.sum
  have hx : m.joint.x*n = m.invOnes.x := Field.div_mul_cancel hn
  have hy : m.joint.y*n = m.invOnes.y := Field.div_mul_cancel hn
  have hz : m.joint.z*n = m.invOnes.z := Field.div_mul_cancel hn
  have hs : n = m.invOnes.x + m.invOnes.y + m.invOnes.z := rfl
  have hne : n ≠ 0 := hn
  change m.a*_ + m.d*_ + m.p*_ = 1 at ex
  change m.d*_ + m.b*_ + m.q*_ = 1 at ey
  change m.p*_ + m.q*_ + m.c*_ = 1 at ez
  unfold Weights.sum stationary act
  exact ⟨by grobner, by grobner, by grobner⟩

variable [LT K]

def PosDef := ∀ v : Weights K, (v.x ≠ 0 ∨ v.y ≠ 0 ∨ v.z ≠ 0) → 0 < m.variance v

/-- T6. Evaluate the quadratic form on the difference of the first two sources. -/
theorem contrast_pos (pd : m.PosDef) : 0 < diffVar m.a m.b m.d := by
  have hp := pd ⟨1,-1,0⟩ (Or.inl Field.zero_ne_one.symm)
  have eqn : m.variance ⟨1,-1,0⟩ = diffVar m.a m.b m.d := by
    unfold variance act diffVar
    grobner
  exact eqn ▸ hp

variable [LE K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

/-- Two unbiased stationary vectors differ by a contrast with zero variance. -/
theorem eq_joint_iff (pd : m.PosDef) (hd : m.det ≠ 0) (hn : m.invOnes.sum ≠ 0)
    (v : Weights K) (hv : v.sum = 1) : v = m.joint ↔ m.stationary v := by
  obtain ⟨hs, hj⟩ := m.joint_properties hd hn
  constructor
  · rintro rfl
    exact hj
  · rintro ⟨hxy, hzy⟩
    obtain ⟨jxy, jzy⟩ := hj
    let e : Weights K := ⟨v.x-m.joint.x, v.y-m.joint.y, v.z-m.joint.z⟩
    have es : e.x + e.y + e.z = 0 := by unfold Weights.sum at hs hv; dsimp [e]; grobner
    have ex : (m.act e).x = (m.act e).y := by unfold act at *; dsimp [e]; grobner
    have ez : (m.act e).z = (m.act e).y := by unfold act at *; dsimp [e]; grobner
    have ev : m.variance e = 0 := by unfold variance; rw [ex, ez]; grobner
    have en : ¬ (e.x ≠ 0 ∨ e.y ≠ 0 ∨ e.z ≠ 0) := fun h => by have := pd e h; grind only
    have eqs : v.x = m.joint.x ∧ v.y = m.joint.y ∧ v.z = m.joint.z := by
      dsimp [e] at en
      grind
    cases v
    cases h : m.joint
    rw [h] at eqs
    obtain ⟨rfl,rfl,rfl⟩ := eqs
    rfl

#print axioms act_invAct
#print axioms joint_properties
#print axioms eq_joint_iff
#print axioms contrast_pos
end Cov
end Sounio.Fusion
