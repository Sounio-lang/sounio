import Init

namespace RobustMany

def total : List Int → Int
  | [] => 0
  | a::xs => a + total xs

def squares : List Int → Int
  | [] => 0
  | a::xs => a*a + squares xs

def risk (r : Int) (xs : List Int) :=
  1000*squares xs + r*(total xs * total xs - squares xs)

theorem sq_nonneg (x : Int) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)

theorem squares_nonneg (xs : List Int) : 0 ≤ squares xs := by
  induction xs with
  | nil => exact Int.le_refl _
  | cons x xs ih => exact Int.add_nonneg (sq_nonneg x) ih

theorem spread (x : Int) (xs : List Int) :
    0 ≤ (xs.length : Int)*x*x - 2*x*total xs + squares xs := by
  induction xs with
  | nil => simp [total,squares]
  | cons y ys ih =>
    simp only [List.length_cons, Int.natCast_add, Int.natCast_one, total, squares]
    have := sq_nonneg (x-y)
    grind

theorem cauchy (xs : List Int) :
    total xs * total xs ≤ (xs.length : Int)*squares xs := by
  induction xs with
  | nil => simp [total,squares]
  | cons y ys ih =>
    simp only [List.length_cons, Int.natCast_add, Int.natCast_one, total, squares]
    have := spread y ys
    grind

theorem psd (r : Int) (xs : List Int)
    (lo : 0 ≤ 1000+((xs.length : Int)-1)*r) (hi : r ≤ 1000) :
    0 ≤ risk r xs := by
  unfold risk
  by_cases h : 0 ≤ r
  · have := Int.mul_nonneg (by omega : 0 ≤ 1000-r) (squares_nonneg xs)
    have := Int.mul_nonneg h (sq_nonneg (total xs))
    grind
  · have := Int.mul_le_mul_of_nonpos_left (by omega : r ≤ 0) (cauchy xs)
    have := Int.mul_nonneg lo (squares_nonneg xs)
    grind

theorem ones (n : Nat) : total (List.replicate n 1) = n ∧
    squares (List.replicate n 1) = n := by
  induction n with
  | zero => simp [total,squares]
  | succ n ih =>
    simp [List.replicate_succ,total,squares,ih]
    omega

theorem necessary (n : Nat) (r : Int) (hn : 0 < (n : Int))
    (h : 1000+((n : Int)-1)*r < 0) : risk r (List.replicate n 1) < 0 := by
  unfold risk
  rw [(ones n).1,(ones n).2]
  have := Int.mul_neg_of_pos_of_neg hn h
  grind

theorem endpoint (lo r hi a b : Int) (hl : lo ≤ r) (hh : r ≤ hi) :
    a+r*b ≤ a+(if b < 0 then lo else hi)*b := by
  split
  · have := Int.mul_le_mul_of_nonpos_right hl (by omega : b ≤ 0)
    omega
  · have := Int.mul_le_mul_of_nonneg_right hh (by omega : 0 ≤ b)
    omega

-- Split off a single deviation. Its quadratic coefficient is
-- independent of rho even on the singular PSD boundary.
theorem step (a r : Int) (xs : List Int) :
    risk r (a::xs) = risk r xs + 1000*a*a + 2*r*total xs*a := by
  simp only [risk,total,squares]
  grind

def quad (a b c x : Int) := a*x*x+b*x+c

theorem corners (a b c l x h : Int) (ha : 0 ≤ a) (hl : l ≤ x) (hh : x ≤ h) :
    quad a b c x ≤ max (quad a b c l) (quad a b c h) := by
  unfold quad
  by_cases s : 0 ≤ 2*a*x+b
  · have d := Int.mul_nonneg ha (sq_nonneg (h-x))
    have e := Int.mul_nonneg s (by omega : 0 ≤ h-x)
    have : a*x*x+b*x+c ≤ a*h*h+b*h+c := by grind
    omega
  · have d := Int.mul_nonneg ha (sq_nonneg (l-x))
    have e := Int.mul_nonneg_of_nonpos_of_nonpos (by omega : 2*a*x+b ≤ 0)
      (by omega : l-x ≤ 0)
    have : a*x*x+b*x+c ≤ a*l*l+b*l+c := by grind
    omega

theorem deviation (r g x u : Int) (xs : List Int) (hl : 0 ≤ x) (hh : x ≤ u) :
    risk r (g*x::xs) ≤ max (risk r (0::xs)) (risk r (g*u::xs)) := by
  rw [step,step,step]
  have h := corners (1000*(g*g)) (2*r*total xs*g) (risk r xs) 0 x u
    (Int.mul_nonneg (by decide) (sq_nonneg g)) hl hh
  unfold quad at h
  grind

-- A nominal coordinate can change every component simultaneously.
def line (t : Int) : List (Int × Int) → List Int
  | [] => []
  | (x,d)::xs => (x+t*d)::line t xs

theorem line_total (t : Int) (xs : List (Int × Int)) :
    total (line t xs) = total (xs.map Prod.fst) + t*total (xs.map Prod.snd) := by
  induction xs with
  | nil => simp [total,line]
  | cons a xs ih =>
    simp only [line,total,List.map_cons,ih]
    grind

def mixed : List (Int × Int) → Int
  | [] => 0
  | (x,d)::xs => x*d + mixed xs

theorem line_squares (t : Int) (xs : List (Int × Int)) :
    squares (line t xs) = squares (xs.map Prod.fst) + 2*t*mixed xs +
      t*t*squares (xs.map Prod.snd) := by
  induction xs with
  | nil => simp [squares,line,mixed]
  | cons a xs ih =>
    simp only [line,squares,List.map_cons,mixed,ih]
    grind

def slope (r : Int) (xs : List (Int × Int)) :=
  2000*mixed xs+2*r*(total (xs.map Prod.fst)*total (xs.map Prod.snd)-mixed xs)

theorem along (t r : Int) (xs : List (Int × Int)) :
    risk r (line t xs) =
      quad (risk r (xs.map Prod.snd)) (slope r xs) (risk r (xs.map Prod.fst)) t := by
  unfold quad risk slope
  rw [line_total,line_squares]
  grind

theorem nominal (r l x h : Int) (xs : List (Int × Int))
    (lo : 0 ≤ 1000+((xs.length : Int)-1)*r) (hi : r ≤ 1000)
    (hl : l ≤ x) (hh : x ≤ h) :
    risk r (line x xs) ≤ max (risk r (line l xs)) (risk r (line h xs)) := by
  rw [along,along,along]
  exact corners _ _ _ _ _ _ (psd r _ (by simpa using lo) hi) hl hh

end RobustMany
#print axioms RobustMany.sq_nonneg
#print axioms RobustMany.squares_nonneg
#print axioms RobustMany.spread
#print axioms RobustMany.cauchy
#print axioms RobustMany.psd
#print axioms RobustMany.ones
#print axioms RobustMany.necessary
#print axioms RobustMany.endpoint
#print axioms RobustMany.step
#print axioms RobustMany.corners
#print axioms RobustMany.deviation
#print axioms RobustMany.line_total
#print axioms RobustMany.line_squares
#print axioms RobustMany.along
#print axioms RobustMany.nominal

namespace RobustMany

-- Reference evaluator. Enumerate each integer deviation independently,
-- using explicit pair products rather than the squared-sum identity.
def moment (shared : Bool) (s t d : Nat) (vertices : List (Int × Int × Int)) : Nat := Id.run do
  let mut worst := 0
  for x in [100,101] do
    for y in [100,101] do
      for z in [100,101] do
        let a : Int := (if shared then z else 2*x-y)*s
        let b : Int := (if shared then z else -x)*t
        let c : Int := (if shared then x+y else 2*z)*d
        for (r,u,v) in vertices do
          let v := 1000*(a*a+b*b+c*c)+2*r*a*b+2*u*a*c+2*v*b*c
          worst := max worst v.toNat
  return worst

def charge (p u : Nat) := (p+u)/(1+u)

def oracle (shared : Bool) (cap : Nat) (vertices : List (Int × Int × Int)) (rms budget p q r : Nat) : String := Id.run do
  let mut values := #[]
  for s in [:cap+1] do
    for t in [:cap+1] do
      for d in [:cap+1] do
        values := values.push (moment shared s t d vertices)
  let mut best := p+q+r+1
  let mut answer := ""
  -- Ascending enumeration, replace even on ties.
  for u in [:cap+1] do
    for v in [:cap+1] do
      if shared && u+v > 5 then continue
      for w in [:cap+1] do
        let c := charge p u + charge q v + charge r w
        let h := ((if shared then (u+v)*w else u*u+u*v+w*w)+999)/1000
        let absolute := h+(if shared then 101*(u+v) else 102*u+101*v)+202*w
        if absolute > budget || rms < h then continue
        let mut worst := 0
        for s in [:u+1] do
          for t in [:v+1] do
            for d in [:w+1] do
              worst := max worst values[(s*(cap+1)+t)*(cap+1)+d]!
        if worst > 1000*(rms-h)^2 || c > best then continue
        let root := ((List.range (rms+1)).find? fun a => worst ≤ 1000*a*a).get!
        let cov := fun a => (a+999)/1000
        let bound := fun (sign : Int) => vertices.foldl (fun best (a,b,c) =>
          max best (if shared then cov ((sign*b).toNat*u*w)+cov ((sign*c).toNat*v*w)
                    else cov ((sign*a).toNat*u*v))) 0
        answer := s!"{u} {v} {w} {c} {root+h} {absolute} {(worst+999)/1000} {-Int.ofNat (bound (-1))} {bound 1}"
        best := c
  return answer

def rho (r : Int) := if r < 0 then s!"RhoN{r.natAbs}" else s!"RhoP{r}"

def table (dir : String) : IO Unit := do
  let paths ← IO.FS.Handle.mk (dir ++ "/paths") .write
  let cases ← IO.FS.Handle.mk (dir ++ "/cases") .write
  for x in [0,1] do
    for y in [0,1] do paths.putStrLn s!"0123456{x}{y}"
  let mut idx := 0
  for shared in [false,true] do
    for (lo,hi) in [(250,750),(-500,-500),(-500,1000),(0,0),(1000,1000),(-333,50)] do
      for limit in [1000,505,0] do
        let cap := if idx = 0 then 10 else 4
        let budget := if idx = 0 then 1300 else 2000
        let p := if idx%3 = 1 then 1 else 500000
        let q := if idx%3 = 1 then 1 else 300000
        let r := if idx%3 = 1 then 1 else 200000
        let plan := oracle shared cap [(lo,lo,lo),(hi,hi,hi)] limit budget p q r
        cases.putStrLn s!"{idx} {shared} {cap} {rho lo},{rho hi} {budget} {limit},{p},{q},{r}"
        let out ← IO.FS.Handle.mk (dir ++ s!"/case{idx}.expected") .write
        for x in [100,101] do
          for y in [100,101] do
            let value := if shared then (x+y)*y else x*x+y*y-x*y
            out.putStrLn s!"2 {value} {plan}"
        idx := idx+1

end RobustMany

namespace RobustMany

-- Componentwise nonnegative increases raise both the sum of squares
-- and the squared total. This justifies the single-corner shortcut.
theorem upper_corner (xs ys : List Int) (r : Int) (hl : 0 ≤ r) (hh : r ≤ 1000)
    (hs : squares xs ≤ squares ys) (hx : 0 ≤ total xs) (ht : total xs ≤ total ys) :
    risk r xs ≤ risk r ys := by
  have h := Int.mul_le_mul_of_nonneg_left hs (by omega : 0 ≤ 1000-r)
  have a := Int.mul_le_mul_of_nonneg_left ht hx
  have b := Int.mul_le_mul_of_nonneg_right ht (by omega : 0 ≤ total ys)
  have c := Int.mul_le_mul_of_nonneg_left (Int.le_trans a b) hl
  unfold risk
  grind

theorem safe_sum (s : Int) (lo : 0 ≤ s) (hi : s ≤ 96038388) :
    1000*s*s+999 ≤ 9223372036854775807 := by
  have h := Int.mul_le_mul_of_nonneg_left hi lo
  have k := Int.mul_le_mul_of_nonneg_right hi (by decide : (0 : Int) ≤ 96038388)
  grind

end RobustMany
#print axioms RobustMany.upper_corner
#print axioms RobustMany.safe_sum
