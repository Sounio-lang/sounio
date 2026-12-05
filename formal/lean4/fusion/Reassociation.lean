import fusion.GLS

/-! Stationarity along the outer binary step gives one row equation. The residual
in the inner contrast gives the other. Reversing A and C reuses the same proof. -/
namespace Sounio.Fusion.Cov
open Lean.Grind
variable {K : Type} [Field K] (m : Cov K)

def inner := rightWeight m.a m.b m.d
def innerVar := binaryVar m.a m.b m.d m.inner
def crossCov := (1-m.inner)*m.p + m.inner*m.q
def outerD := diffVar m.innerVar m.c m.crossCov
def outer := rightWeight m.innerVar m.c m.crossCov
def leftTree : Weights K := ⟨(1-m.outer)*(1-m.inner), (1-m.outer)*m.inner, m.outer⟩
def rightTree := m.reverse.leftTree.reverse

def L := (m.p-m.q)*(m.a*m.b-m.d^2-(m.b-m.d)*m.p-(m.a-m.d)*m.q)
def R := (m.d-m.p)*(m.b*m.c-m.q^2-(m.c-m.q)*m.d-(m.b-m.q)*m.p)
def regular := diffVar m.a m.b m.d ≠ 0 ∧ m.outerD ≠ 0

private theorem swap_weight (a b d : K) (h : diffVar a b d ≠ 0) :
    rightWeight b a d = 1-rightWeight a b d := by
  rw [(binary_weights h).1]
  unfold rightWeight
  rw [show diffVar b a d = diffVar a b d by unfold diffVar; grobner]

/-- The reflected implementation is exactly the literal A(BC) evaluation,
including the covariance of A with the already weighted BC child. -/
theorem rightTree_in_order (h : m.reverse.regular) :
    let t := rightWeight m.b m.c m.q
    let v := binaryVar m.b m.c m.q t
    let k := (1-t)*m.d+t*m.p
    let u := rightWeight m.a v k
    m.rightTree = ⟨1-u, u*(1-t), u*t⟩ := by
  let t := rightWeight m.b m.c m.q
  have ht : t = 1-m.reverse.inner := swap_weight _ _ _ h.1
  have hv : binaryVar m.b m.c m.q t = m.reverse.innerVar := by
    rw [ht]
    unfold innerVar binaryVar
    change _ = (1-m.reverse.inner)^2*m.c + 2*(1-m.reverse.inner)*m.reverse.inner*m.q +
      m.reverse.inner^2*m.b
    grobner
  have hk : (1-t)*m.d+t*m.p = m.reverse.crossCov := by
    rw [ht]
    change _ = (1-m.reverse.inner)*m.p + m.reverse.inner*m.d
    grobner
  let u := rightWeight m.a (binaryVar m.b m.c m.q t) ((1-t)*m.d+t*m.p)
  have hu : u = 1-m.reverse.outer := by
    dsimp only [u]
    rw [hv,hk]
    exact swap_weight _ _ _ h.2
  change m.rightTree = ⟨1-u, u*(1-t), u*t⟩
  rw [ht,hu]
  unfold rightTree leftTree Weights.reverse
  congr 1 <;> grobner

private theorem left_sum : m.leftTree.sum = 1 := by unfold Weights.sum leftTree; grobner

private theorem reverse_act (v : Weights K) :
    m.reverse.act v.reverse = (m.act v).reverse := by
  unfold act reverse Weights.reverse
  congr 1 <;> grobner

private theorem outer_stationary (h : m.outerD ≠ 0) :
    (1-m.inner)*((m.act m.leftTree).x-(m.act m.leftTree).y) =
      (m.act m.leftTree).z-(m.act m.leftTree).y := by
  have hz : m.outer*m.outerD = m.innerVar-m.crossCov := weight_equation h
  unfold outerD diffVar innerVar binaryVar crossCov at hz
  unfold act leftTree
  grobner

private theorem inner_residual (h : diffVar m.a m.b m.d ≠ 0) :
    (m.act m.leftTree).x - (m.act m.leftTree).y = (m.p-m.q)*m.outer := by
  have ht : m.inner*diffVar m.a m.b m.d = m.a-m.d := weight_equation h
  unfold diffVar at ht
  unfold act leftTree
  grobner

private theorem numerator (h : diffVar m.a m.b m.d ≠ 0) :
    diffVar m.a m.b m.d * (m.innerVar-m.crossCov) =
      m.a*m.b-m.d^2-(m.b-m.d)*m.p-(m.a-m.d)*m.q := by
  have ht : m.inner*diffVar m.a m.b m.d = m.a-m.d := weight_equation h
  unfold diffVar at ht ⊢
  unfold innerVar binaryVar crossCov
  grobner

private theorem left_stationary_iff (h : m.regular) : m.stationary m.leftTree ↔ m.L = 0 := by
  obtain ⟨hd, he⟩ := h
  have e1 := m.outer_stationary he
  have e2 := m.inner_residual hd
  have e3 := m.numerator hd
  have e4 : m.outer*m.outerD = m.innerVar-m.crossCov := weight_equation he
  have cert : ((m.act m.leftTree).x - (m.act m.leftTree).y) *
      (m.outerD * diffVar m.a m.b m.d) = m.L := by
    rw [e2]
    unfold L
    rw [← e3, ← e4]
    grobner
  unfold stationary
  constructor
  · rintro ⟨hx, _⟩
    rw [← cert, hx]
    grobner
  · intro hl
    rw [hl] at cert
    have denominator : m.outerD * diffVar m.a m.b m.d ≠ 0 := fun h =>
      (Field.of_mul_eq_zero h).elim he hd
    have e := (Field.of_mul_eq_zero cert).resolve_right denominator
    exact ⟨by grobner, by grobner⟩

private theorem right_sum : m.rightTree.sum = 1 := by
  have h := m.reverse.left_sum
  unfold rightTree Weights.sum Weights.reverse at *
  grobner

private theorem right_stationary_iff (h : m.reverse.regular) :
    m.stationary m.rightTree ↔ m.R = 0 := by
  have swapped := m.reverse_act m.rightTree
  change m.reverse.act m.reverse.leftTree = (m.act m.rightTree).reverse at swapped
  have rows : m.stationary m.rightTree ↔ m.reverse.stationary m.reverse.leftTree := by
    unfold stationary
    rw [swapped]
    exact and_comm
  rw [rows, m.reverse.left_stationary_iff h]
  unfold L R reverse
  constructor <;> intro eqn <;> grobner

/-- Two outer stationarity conditions through the same weight vector. In the
nonstationary case the two search lines coincide with the A–C edge. -/
private theorem common_lines {k j z x ga gc : K}
    (leftLine : x = (1-z)*k) (rightLine : z = (1-x)*j)
    (leftNormal : k*ga = gc) (rightNormal : j*gc = ga) :
    (ga = 0 ∧ gc = 0) ∨ (k = 1 ∧ j = 1) := by
  by_cases ha : ga = 0
  · exact Or.inl ⟨ha, by grobner⟩
  · have product : (k*j-1)*ga = 0 := by grobner
    have parallel := (Field.of_mul_eq_zero product).resolve_right ha
    exact Or.inr ⟨by grobner, by grobner⟩

private theorem inner_zero_iff (h : diffVar m.a m.b m.d ≠ 0) : m.inner = 0 ↔ m.d = m.a := by
  have e : m.inner * diffVar m.a m.b m.d = m.a-m.d := weight_equation h
  constructor
  · intro he
    rw [he] at e
    grobner
  · intro he
    have hz : m.inner * diffVar m.a m.b m.d = 0 := by rw [e, he]; grobner
    exact (Field.of_mul_eq_zero hz).resolve_right h

private theorem outer_on_edge (h : m.inner = 0) (he : m.outerD ≠ 0) :
    m.outer * (m.a+m.c-2*m.p) = m.a-m.p ∧ m.a+m.c-2*m.p ≠ 0 := by
  have varA : m.innerVar = m.a := by unfold innerVar binaryVar; rw [h]; grobner
  have covAC : m.crossCov = m.p := by unfold crossCov; rw [h]; grobner
  have eqn : m.outer*m.outerD = m.innerVar-m.crossCov := weight_equation he
  unfold outerD diffVar at eqn he
  rw [varA, covAC] at eqn he
  exact ⟨eqn, he⟩

private theorem edge_agreement (hl : m.regular) (hr : m.reverse.regular)
    (ha : m.d = m.a) (hc : m.q = m.c) : m.leftTree = m.rightTree := by
  have h := (m.inner_zero_iff hl.1).mpr ha
  have r := (m.reverse.inner_zero_iff hr.1).mpr hc
  obtain ⟨el, nz⟩ := m.outer_on_edge h hl.2
  have er := (m.reverse.outer_on_edge r hr.2).1
  change m.reverse.outer * (m.c+m.a-2*m.p) = m.c-m.p at er
  have complement : m.outer + m.reverse.outer = 1 := by
    have eqn : (m.outer+m.reverse.outer-1) * (m.a+m.c-2*m.p) = 0 := by grobner
    have := (Field.of_mul_eq_zero eqn).resolve_right nz
    grobner
  unfold rightTree leftTree Weights.reverse
  rw [h,r]
  congr 1 <;> grobner

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

/-- T1 for (AB)C, with its two binary denominators and the inverse normalizer. -/
theorem left_eq_joint (pd : m.PosDef) (hd : m.det ≠ 0) (hn : m.invOnes.sum ≠ 0)
    (h : m.regular) : m.leftTree = m.joint ↔ m.L = 0 :=
  (m.eq_joint_iff pd hd hn _ m.left_sum).trans (m.left_stationary_iff h)

/-- T1 for A(BC), using the reversed coordinates for its inner and outer step. -/
theorem right_eq_joint (pd : m.PosDef) (hd : m.det ≠ 0) (hn : m.invOnes.sum ≠ 0)
    (h : m.reverse.regular) : m.rightTree = m.joint ↔ m.R = 0 :=
  (m.eq_joint_iff pd hd hn _ m.right_sum).trans (m.right_stationary_iff h)

/-- T2. Agreement away from the joint optimum is possible precisely when both
inner steps discard B, leaving the same binary fusion of A and C. -/
theorem tree_agreement (pd : m.PosDef) (hd : m.det ≠ 0) (hn : m.invOnes.sum ≠ 0)
    (hl : m.regular) (hr : m.reverse.regular) :
    m.leftTree = m.rightTree ↔ (m.L = 0 ∧ m.R = 0) ∨ (m.d = m.a ∧ m.q = m.c) := by
  constructor
  · intro eqn
    have l := m.outer_stationary hl.2
    have r := m.reverse.outer_stationary hr.2
    have flip := m.reverse_act m.rightTree
    change m.reverse.act m.reverse.leftTree = (m.act m.rightTree).reverse at flip
    rw [flip, ← eqn] at r
    have hx := congrArg Weights.x eqn
    have hz := congrArg Weights.z eqn
    change (1-m.outer)*(1-m.inner) = m.reverse.outer at hx
    change m.outer = (1-m.reverse.outer)*(1-m.reverse.inner) at hz
    rcases common_lines hx.symm hz l r with ⟨ex, ez⟩ | ⟨ek, ej⟩
    · have st : m.stationary m.leftTree := ⟨by grobner, by grobner⟩
      exact Or.inl ⟨(m.left_stationary_iff hl).mp st,
        (m.right_stationary_iff hr).mp (eqn ▸ st)⟩
    · exact Or.inr ⟨(m.inner_zero_iff hl.1).mp (by grobner),
        (m.reverse.inner_zero_iff hr.1).mp (by grobner)⟩
  · rintro (⟨l,r⟩ | ⟨a,c⟩)
    · exact ((m.left_eq_joint pd hd hn hl).mpr l).trans ((m.right_eq_joint pd hd hn hr).mpr r).symm
    · exact m.edge_agreement hl hr a c

#print axioms rightTree_in_order
#print axioms tree_agreement
#print axioms left_eq_joint
#print axioms right_eq_joint
end Sounio.Fusion.Cov
