import RobustMany

namespace RobustBox

-- One entry of the strict upper triangle, together with the two
-- components of the vector used in this quadratic form.
structure Edge where
  x : Int
  y : Int
  lo : Int
  hi : Int
  r : Int
  ordered : lo ≤ r ∧ r ≤ hi

def value (f : Edge → Int) : List Edge → Int
  | [] => 0
  | e::es => 2*e.x*e.y*f e + value f es

def low (e : Edge) := if e.x*e.y < 0 then e.hi else e.lo
def high (e : Edge) := if e.x*e.y < 0 then e.lo else e.hi

theorem endpoints (e : Edge) :
    2*e.x*e.y*low e ≤ 2*e.x*e.y*e.r ∧ 2*e.x*e.y*e.r ≤ 2*e.x*e.y*high e := by
  obtain ⟨a,b⟩ := e.ordered
  unfold low high
  rw [Int.mul_assoc 2 e.x e.y]
  split
  · have h : 2*(e.x*e.y) ≤ 0 := by omega
    exact ⟨Int.mul_le_mul_of_nonpos_left h b, Int.mul_le_mul_of_nonpos_left h a⟩
  · have h : 0 ≤ 2*(e.x*e.y) := by omega
    exact ⟨Int.mul_le_mul_of_nonneg_left a h, Int.mul_le_mul_of_nonneg_left b h⟩

theorem envelope (es : List Edge) :
    value low es ≤ value Edge.r es ∧ value Edge.r es ≤ value high es := by
  induction es with
  | nil => simp [value]
  | cons e es ih =>
    exact ⟨Int.add_le_add (endpoints e).1 ih.1, Int.add_le_add (endpoints e).2 ih.2⟩

theorem orthant (e : Edge) :
    2*e.x*e.y*low e =
      2*e.x*e.y*(if (e.x < 0 ↔ e.y < 0) then e.lo else e.hi) := by
  unfold low
  by_cases x : e.x < 0 <;> by_cases y : e.y < 0
  · have := Int.mul_nonneg_of_nonpos_of_nonpos (Int.le_of_lt x) (Int.le_of_lt y)
    simp [x,y,Int.not_lt.mpr this]
  · by_cases z : e.y = 0
    · simp [z]
    have := Int.mul_neg_of_neg_of_pos x (by omega : 0 < e.y)
    simp [x,y,this]
  · by_cases z : e.x = 0
    · simp [z]
    have := Int.mul_neg_of_pos_of_neg (by omega : 0 < e.x) y
    simp [x,y,this]
  · have := Int.mul_nonneg (by omega : 0 ≤ e.x) (by omega : 0 ≤ e.y)
    simp [x,y,Int.not_lt.mpr this]

theorem box_nonnegative (es : List Edge) (diag : Int) (h : 0 ≤ diag + value low es) :
    0 ≤ diag + value Edge.r es := by
  have := (envelope es).1
  omega

theorem maximize (es : List Edge) (diag cap : Int) (h : diag + value high es ≤ cap) :
    diag + value Edge.r es ≤ cap := by
  have := (envelope es).2
  omega

theorem dominant_edge (a r x y : Int) (hl : -a ≤ r) (hh : r ≤ a) :
    0 ≤ a*x*x+2*r*x*y+a*y*y := by
  have := Int.mul_nonneg (by omega : 0 ≤ a+r) (RobustMany.sq_nonneg (x+y))
  have := Int.mul_nonneg (by omega : 0 ≤ a-r) (RobustMany.sq_nonneg (x-y))
  grind

-- Schur complement in scaled form. The previous minor is positive
-- and the updated block is obtained by exact division.
theorem schur (p x b c prev next : Int) (h : prev*next = p*c-b*b) :
    p*(p*x*x+2*b*x+c) = (p*x+b)*(p*x+b)+prev*next := by grind

theorem positive_pivot (p x b c prev next : Int) (hp : 0 < p)
    (hd : 0 < prev) (hn : 0 ≤ next) (h : prev*next = p*c-b*b) :
    0 ≤ p*x*x+2*b*x+c := by
  have := RobustMany.sq_nonneg (p*x+b)
  have := Int.mul_nonneg (Int.le_of_lt hd) hn
  have := schur p x b c prev next h
  by_cases bad : p*x*x+2*b*x+c < 0
  · have := Int.mul_neg_of_pos_of_neg hp bad
    omega
  · omega

theorem zero_pivot (b c : Int) (h : ∀ x : Int, 0 ≤ 2*b*x+c) : b = 0 := by
  have a := h (c+1)
  have d := h (-(c+1))
  have e := h 0
  by_cases pos : 0 < b
  · have := Int.mul_nonneg (by omega : 0 ≤ b-1) (by omega : 0 ≤ c+1)
    grind
  by_cases neg : b < 0
  · have := Int.mul_nonneg (by omega : 0 ≤ -b-1) (by omega : 0 ≤ c+1)
    grind
  omega

end RobustBox
#print axioms RobustBox.endpoints
#print axioms RobustBox.envelope
#print axioms RobustBox.orthant
#print axioms RobustBox.box_nonnegative
#print axioms RobustBox.maximize
#print axioms RobustBox.dominant_edge
#print axioms RobustBox.schur
#print axioms RobustBox.positive_pivot
#print axioms RobustBox.zero_pivot

namespace RobustBox
open RobustMany

abbrev RangePair := Int × Int

def vertices (a b c : RangePair) : List (Int × Int × Int) := Id.run do
  let mut out := []
  for x in [a.1,a.2] do
    for y in [b.1,b.2] do
      for z in [c.1,c.2] do
        out := (x,y,z)::out
  return out

-- Independent 3x3 check: all principal minors at all eight vertices.
def valid (points : List (Int × Int × Int)) : Bool :=
  points.all fun (x,y,z) =>
    x*x ≤ 1000000 && y*y ≤ 1000000 && z*z ≤ 1000000 &&
    1000000000+2*x*y*z ≥ 1000*(x*x+y*y+z*z)

-- A common parameter stays feasible on [0,900]. Independent
-- coordinates include a negative determinant at (0,900,900).
theorem mixed_corner :
    valid [(0,0,0), (900,900,900)] = true ∧
    valid [(0,900,900)] = false ∧
    valid (vertices (0,900) (0,900) (0,900)) = false := by decide

#print axioms RobustBox.mixed_corner

def label (a : RangePair) := s!"{rho a.1},{rho a.2}"

def table (dir : String) : IO Unit := do
  let paths ← IO.FS.Handle.mk (dir ++ "/paths") .write
  let cases ← IO.FS.Handle.mk (dir ++ "/cases") .write
  let filters ← IO.FS.Handle.mk (dir ++ "/filters") .write
  for x in [0,1] do
    for y in [0,1] do paths.putStrLn s!"0123456{x}{y}"
  let mut idx := 0
  let designs : List (RangePair × RangePair × RangePair) := [
    ((-400,200),(100,500),(-100,300)),
    ((500,800),(600,700),(600,750)),
    ((-700,-600),(-800,-500),(550,700)),
    ((1000,1000),(500,500),(500,500)),
    ((800,800),(600,600),(0,0)),
    ((-500,500),(-500,500),(-500,500))]
  for (a,b,c) in designs do
    let points := vertices a b c
    unless valid points do throw (IO.userError "invalid oracle fixture")
    for shared in [false,true] do
      for limit in [1000,555,200] do
        let cap := if idx = 0 then 10 else 4
        let budget := if idx = 0 then 1300 else 2000
        let plan := oracle shared cap points limit budget 500000 300000 200000
        cases.putStrLn s!"{idx} {shared} {cap} {label a},{label b},{label c} {budget} {limit}"
        let out ← IO.FS.Handle.mk (dir ++ s!"/case{idx}.expected") .write
        for x in [100,101] do
          for y in [100,101] do
            let value := if shared then (x+y)*y else x*x+y*y-x*y
            out.putStrLn s!"2 {value} {plan}"
        idx := idx+1
  let ranges : List RangePair := [(0,900),(-850,-550),(450,700),(-100,200),(0,0)]
  for a in ranges do
    for b in ranges do
      for c in ranges do
        filters.putStrLn s!"{valid (vertices a b c)} {label a},{label b},{label c}"

end RobustBox

namespace RobustBox

-- At each bit the scaled remainder stays in [0,d). Starting from
-- zero, the invariant identifies the exact quotient if the final
-- remainder vanishes. This is independent of the chosen limb layout.
theorem bit_step (d q rem x bit : Int) (hr : 0 ≤ rem)
    (hs : rem < d) (h : x = d*q + rem) (hb : bit = 0 ∨ bit = 1) :
    let take := if d ≤ 2*rem+bit then (1 : Int) else 0
    let next := 2*rem+bit-d*take
    2*x+bit = d*(2*q+take)+next ∧ 0 ≤ next ∧ next < d := by
  dsimp
  split <;> constructor
  all_goals first | omega | grind

theorem division (d q q' x : Int) (hd : 0 < d) (h : x = d*q) (h' : x = d*q') :
    q = q' := by
  have a : d*q = d*q' := h.symm.trans h'
  exact Int.eq_of_mul_eq_mul_left (by omega : d ≠ 0) a

-- A negative Schur form has an integer witness after scaling the
-- trailing vector by the pivot. No field division is necessary.
theorem negative_pivot_step (p b c prev next : Int) (hp : 0 < p)
    (hd : 0 < prev) (hn : next < 0) (h : prev*next = p*c-b*b) :
    p*(-b)*(-b)+2*b*p*(-b)+p*p*c < 0 := by
  have := Int.mul_neg_of_pos_of_neg hp (Int.mul_neg_of_pos_of_neg hd hn)
  have eq : p*(-b)*(-b)+2*b*p*(-b)+p*p*c = p*(prev*next) := by grind
  omega

end RobustBox
#print axioms RobustBox.bit_step
#print axioms RobustBox.division
#print axioms RobustBox.negative_pivot_step
