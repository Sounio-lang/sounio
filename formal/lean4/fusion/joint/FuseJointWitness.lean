import Init.Data.Rat

/-! Exact arithmetic for the three-reading witness in ADR-034.
The coordinates of an error are sensitivities to independent unit-variance
sources U, V, T. All covariance calculations keep these coordinates. -/
namespace Fusion.Witness

abbrev Triple := Rat × Rat × Rat

def dot (x y : Triple) : Rat := x.1*y.1 + x.2.1*y.2.1 + x.2.2*y.2.2

def combine (p : Rat) (x y : Triple) : Triple :=
  (p*x.1 + (1-p)*y.1, p*x.2.1 + (1-p)*y.2.1, p*x.2.2 + (1-p)*y.2.2)

def a : Triple := (1,0,0)
def b : Triple := (0,1,0)
def c : Triple := (0,0,1)

/-- Map observation weights to source sensitivities for U, U+V+T, V. -/
def error (w : Triple) : Triple := (w.1 + w.2.1, w.2.1 + w.2.2, w.2.1)
def cov (x y : Triple) : Rat := dot (error x) (error y)

def seq (x y : Triple) : Triple :=
  combine ((cov y y - cov x y) / (cov x x + cov y y - 2*cov x y)) x y

/-- Every division in the two indicated trees has a strictly positive denominator. -/
theorem adr034_binary :
    seq a b = a ∧ seq b c = c ∧
    seq (seq a b) c = (1/2, 0, 1/2) ∧ seq a (seq b c) = (1/2, 0, 1/2) ∧
    cov (seq (seq a b) c) (seq (seq a b) c) = 1/2 ∧
    (cov a a + cov b b - 2*cov a b, cov b b + cov c c - 2*cov b c,
      cov a a + cov c c - 2*cov a c) = (2,2,2) := by decide +kernel

/-- The unnormalized inverse-covariance direction solves Σu = 1.
Its normalization gives the signed weights and the reciprocal-information variance. -/
theorem adr034_joint :
    let u : Triple := (2,-1,2)
    let s := u.1 + u.2.1 + u.2.2
    let w : Triple := (u.1/s, u.2.1/s, u.2.2/s)
    (cov a u, cov b u, cov c u) = (1,1,1) ∧
    w = (2/3,-1/3,2/3) ∧ cov w w = 1/3 ∧ cov w w < cov (seq a (seq b c)) (seq a (seq b c)) := by
  decide +kernel

def supp (w : Triple) : List (Fin 3) :=
  let e := error w
  ([0,1,2] : List (Fin 3)).filter fun i => ([e.1,e.2.1,e.2.2][i.val]!) != 0

theorem adr034_laminar :
    supp a ⊆ supp b ∧ supp c ⊆ supp b ∧ (supp a).all (fun i => !(supp c).contains i) = true ∧
    (cov a a, cov a b, cov a c) = (1,1,0) ∧
    (cov b a, cov b b, cov b c) = (1,3,1) ∧
    (cov c a, cov c b, cov c c) = (0,1,1) := by decide +kernel

/-- A second unit-noise realization of the very same covariance. The first
and third rows have intersecting supports and each has private coordinates. -/
def overlapRows : List (List Rat) :=
  [[1/2,1/2,1/2,1/2,0,0,0], [1,0,1/2,1/2,1/2,1/2,1], [1/2,-1/2,0,0,1/2,1/2,0]]

private def supportOf (row : List Rat) : List Nat :=
  (List.range row.length).filter fun i => row[i]! != 0

theorem adr034_partial_overlap :
    let rows := overlapRows
    let left := supportOf rows[0]!
    let right := supportOf rows[2]!
    0 ∈ left ∧ 0 ∈ right ∧ ¬ left ⊆ right ∧ ¬ right ⊆ left ∧
      rows.map (fun x => rows.map fun y => (List.zipWith (· * ·) x y).sum) =
        [[1,1,0],[1,3,1],[0,1,1]] := by decide +kernel

#print axioms adr034_partial_overlap
#print axioms adr034_binary
#print axioms adr034_joint
#print axioms adr034_laminar
end Fusion.Witness
