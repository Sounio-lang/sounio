namespace TestMartingales

def scale : Nat := 1000000
def cap : Nat := 1000000000000
def factor (p b : Nat) (hit : Bool) :=
  (scale - b*p) + if hit then b*1000 else 0
def step (p b x : Nat) (hit : Bool) := min cap (x*factor p b hit / scale)
def blend (w x y : Nat) := (w*x + (1000-w)*y)/1000

theorem stake_bound {p b : Nat} (hp : p ≤ 1000) (hb : b ≤ 1000) : b*p ≤ scale :=
  Nat.mul_le_mul hb hp

theorem product_bound {p b x : Nat} (hb : b ≤ 1000) (hx : x ≤ cap) (bit : Bool) :
    x*factor p b bit < 2^63 := by
  have h : factor p b bit ≤ 2000000 := by
    unfold factor scale
    split <;> omega
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul hx h) (by decide)

-- u,v are the masses of success and failure at a node. The stake is
-- shared by both branches and may depend on the full preceding path.
theorem drift_identity {p b : Nat} (hp : p ≤ 1000) (hb : b ≤ 1000) (u v : Nat) :
    u * factor p b true + v * factor p b false + (u+v)*(b*p) =
      (u+v)*scale + b*(u*1000) := by
  simp only [factor,if_true,Bool.false_eq_true,if_false,Nat.add_zero,Nat.mul_add]
  rw [show b*(u*1000) = u*(b*1000) by ac_rfl]
  have h := Nat.mul_add (u+v) (scale-b*p) (b*p)
  rw [Nat.sub_add_cancel (stake_bound hp hb),Nat.add_mul _ _ (scale-b*p)] at h
  omega

theorem fair {p b u v : Nat} (hp : p ≤ 1000) (hb : b ≤ 1000) (h : u*1000 = (u+v)*p) :
    u*factor p b true + v*factor p b false = (u+v)*scale := by
  have d := drift_identity hp hb u v
  rw [h,show b*((u+v)*p) = (u+v)*(b*p) by ac_rfl] at d
  omega

theorem conservative (p b x : Nat) (bit : Bool) :
    step p b x bit * scale ≤ x*factor p b bit :=
  Nat.le_trans (Nat.mul_le_mul_right _ (Nat.min_le_right _ _)) (Nat.div_mul_le_self _ _)

theorem conditional {p b u v : Nat} (hp : p ≤ 1000) (hb : b ≤ 1000)
    (h : u*1000 ≤ (u+v)*p) (x : Nat) :
    u*step p b x true + v*step p b x false ≤ (u+v)*x := by
  have d := drift_identity hp hb u v
  have l := Nat.mul_le_mul_left b h
  rw [show b*((u+v)*p) = (u+v)*(b*p) by ac_rfl] at l
  have m : u*factor p b true + v*factor p b false ≤ (u+v)*scale := by omega
  apply Nat.le_of_mul_le_mul_right _ (show 0 < scale by decide)
  rw [Nat.add_mul,Nat.mul_assoc,Nat.mul_assoc v]
  refine Nat.le_trans (Nat.add_le_add (Nat.mul_le_mul_left _ (conservative _ _ _ _))
    (Nat.mul_le_mul_left _ (conservative _ _ _ _))) ?_
  rw [Nat.mul_left_comm u x,Nat.mul_left_comm v x,← Nat.mul_add,Nat.mul_comm (u+v) x,Nat.mul_assoc]
  exact Nat.mul_le_mul_left _ m

-- A weighted binary experiment stopped at an arbitrary bounded stopping
-- time, or at the first Ville crossing, whichever occurs first.
-- Indices are component capitals, total mass, aggregate stopped e-value
-- and mass that has crossed. No common denominator is needed across nodes.
inductive Run (p w a : Nat) : Nat → Nat → Nat → Nat → Nat → Prop where
  | endBelow (x y m : Nat) (below : blend w x y * a < cap) :
      Run p w a x y m (m * blend w x y) 0
  | reject (x y m : Nat) (above : cap ≤ blend w x y * a) :
      Run p w a x y m (m * blend w x y) m
  | branch {x y u v l r h k : Nat} (b c : Nat) (hb : b ≤ 1000) (hc : c ≤ 1000)
      (below : blend w x y * a < cap) (null : u*1000 ≤ (u+v)*p)
      (yes : Run p w a (step p b x true) (step p c y true) u l h)
      (no : Run p w a (step p b x false) (step p c y false) v r k) :
      Run p w a x y (u+v) (l+r) (h+k)

def capital (w x y : Nat) := w*x + (1000-w)*y

theorem mixture_step {p b c u v : Nat} (hp : p ≤ 1000) (hb : b ≤ 1000) (hc : c ≤ 1000)
    (h : u*1000 ≤ (u+v)*p) (w x y : Nat) :
    u*capital w (step p b x true) (step p c y true) +
    v*capital w (step p b x false) (step p c y false) ≤ (u+v)*capital w x y := by
  have m := Nat.add_le_add (Nat.mul_le_mul_left w (conditional hp hb h x))
    (Nat.mul_le_mul_left (1000-w) (conditional hp hc h y))
  unfold capital
  simp only [Nat.mul_add] at m ⊢
  rw [Nat.mul_left_comm u w,Nat.mul_left_comm u (1000-w),
      Nat.mul_left_comm v w,Nat.mul_left_comm v (1000-w),
      Nat.mul_left_comm (u+v) w,Nat.mul_left_comm (u+v) (1000-w)]
  omega

theorem stopped_bound {p w a x y m e hit : Nat} (hp : p ≤ 1000)
    (run : Run p w a x y m e hit) :
    e*1000 ≤ m*capital w x y ∧ hit*cap ≤ e*a := by
  induction run with
  | endBelow x y m below =>
    rw [Nat.mul_assoc]
    exact ⟨Nat.mul_le_mul_left _ (Nat.div_mul_le_self _ _),by simp⟩
  | reject x y m above =>
    rw [Nat.mul_assoc,Nat.mul_assoc m (blend w x y) a]
    exact ⟨Nat.mul_le_mul_left _ (Nat.div_mul_le_self _ _),Nat.mul_le_mul_left _ above⟩
  | branch b c hb hc _ null _ _ l r =>
    simp only [Nat.add_mul]
    exact ⟨Nat.le_trans (Nat.add_le_add l.1 r.1) (by
      rw [← Nat.add_mul]
      exact mixture_step hp hb hc null _ _ _), Nat.add_le_add l.2 r.2⟩

theorem evalue {p w a m e hit : Nat} (hp : p ≤ 1000) (hw : w ≤ 1000)
    (run : Run p w a scale scale m e hit) : e ≤ m*scale := by
  have h := (stopped_bound hp run).1
  unfold capital at h
  rw [← Nat.add_mul,Nat.add_sub_of_le hw,Nat.mul_comm 1000,← Nat.mul_assoc] at h
  omega

theorem ville {p w a m e hit : Nat} (hp : p ≤ 1000) (hw : w ≤ 1000)
    (run : Run p w a scale scale m e hit) : hit*scale ≤ m*a := by
  have h := Nat.le_trans (stopped_bound hp run).2 (Nat.mul_le_mul_right a (evalue hp hw run))
  apply Nat.le_of_mul_le_mul_right _ (show 0 < scale by decide)
  rw [Nat.mul_assoc,Nat.mul_right_comm m]
  exact h

theorem merge_evalues {w x y m : Nat} (hw : w ≤ 1000)
    (hx : x ≤ m*scale) (hy : y ≤ m*scale) :
    capital w x y ≤ 1000*(m*scale) := by
  have h := Nat.add_le_add (Nat.mul_le_mul_left w hx) (Nat.mul_le_mul_left (1000-w) hy)
  rw [← Nat.add_mul,Nat.add_sub_of_le hw] at h
  exact h

-- Pointwise rounding never creates extra expectation. In particular
-- fixed mixtures need no independence between the two stopped values.
theorem rounded_merge {w x y m z : Nat} (hw : w ≤ 1000)
    (hx : x ≤ m*scale) (hy : y ≤ m*scale) (hz : z*1000 ≤ capital w x y) :
    z ≤ m*scale := by
  have h := Nat.le_trans hz (merge_evalues hw hx hy)
  omega

theorem blend_floor (w x y : Nat) : blend w x y * 1000 ≤ capital w x y :=
  Nat.div_mul_le_self _ _

theorem blend_cap {w x y : Nat} (hw : w ≤ 1000) (hx : x ≤ cap) (hy : y ≤ cap) :
    blend w x y ≤ cap := by
  have h := Nat.add_le_add (Nat.mul_le_mul_left w hx) (Nat.mul_le_mul_left (1000-w) hy)
  rw [← Nat.add_mul,Nat.add_sub_of_le hw] at h
  have l := Nat.le_trans (blend_floor w x y) h
  omega

-- Joint outcomes may be dependent. Repetition represents multiplicity
-- in a finite integer-weight law.
def total (paths : List (Nat × Nat)) (f : Nat × Nat → Nat) :=
  (paths.map f).sum

theorem merge_floor_sum (w : Nat) (paths : List (Nat × Nat)) :
    total paths (fun z => blend w z.1 z.2) * 1000 ≤
      capital w (total paths Prod.fst) (total paths Prod.snd) := by
  induction paths with
  | nil => simp [total,capital]
  | cons z zs ih =>
    have h := blend_floor w z.1 z.2
    simp only [total,List.map_cons,List.sum_cons,capital,Nat.add_mul,Nat.mul_add] at ih h ⊢
    refine Nat.le_trans (Nat.add_le_add h ih) ?_
    exact Nat.le_of_eq (by ac_rfl)

theorem same_data_merge (w : Nat) (hw : w ≤ 1000) (paths : List (Nat × Nat))
    (left : total paths Prod.fst ≤ paths.length*scale)
    (right : total paths Prod.snd ≤ paths.length*scale) :
    total paths (fun z => blend w z.1 z.2) ≤ paths.length*scale :=
  rounded_merge hw left right (merge_floor_sum w paths)

-- A one-step fair coin gives values 1.5 and 0.5. Reusing the draw
-- in a product or keeping the running maximum need not yield an e-value.
theorem dependent_product_counterexample :
    let x := step 500 1000 scale true
    let y := step 500 1000 scale false
    x+y = 2*scale ∧ x*x+y*y > 2*scale*scale ∧ max scale x + max scale y > 2*scale := by
  decide

structure Design where
  p : Nat
  fixed : Nat
  first : Nat
  yes : Nat
  no : Nat
  weight : Nat
  alpha : Nat
  other : Nat
  share : Nat

def grid : List Design := [
  ⟨500,800,500,1000,100,600,50000,10000,250⟩,
  ⟨500,1000,0,0,0,1000,250000,1,0⟩,
  ⟨1,1000,1000,1000,0,1,1,1,1000⟩,
  ⟨999,1000,333,0,1000,999,999999,500000,333⟩,
  ⟨720,0,500,250,990,0,100000,9999,800⟩,
  ⟨500,0,0,0,0,500,50000,50000,500⟩]

def digits (n : Nat) : List String :=
  (List.range (2^n)).map fun i => String.ofList ((List.range n).map fun j =>
    if i / 2^j % 2 == 0 then '0' else '1')

def examples := ["","0","1","10","01","11","10101111","11111111","111111111",
  "1111111110","1111111101","111111111111","1111111111110000",
  String.ofList (List.replicate 50 '1'),String.ofList (List.replicate 90 '0'),
  String.join (List.replicate 80 "110")]

structure Outcome where
  status : Nat
  count : Nat
  hits : Nat
  value : Nat
  deriving Inhabited

-- Independent arithmetic: add a floored gain or subtract a ceiled loss.
def update (p bet x : Nat) (ok : Bool) :=
  if ok then min cap (x + x*bet*(1000-p)/scale)
  else x - (x*bet*p + scale-1)/scale

theorem loss_floor {x loss d : Nat} (hd : 0 < d) (h : loss ≤ x*d) :
    x - (loss+d-1)/d = (x*d-loss)/d := by
  let q := (loss+d-1)/d
  have lo : q*d ≤ loss+d-1 := Nat.div_mul_le_self _ _
  have hi : loss+d-1 < (q+1)*d :=
    (Nat.div_lt_iff_lt_mul hd).mp (Nat.lt_succ_self q)
  have le : q ≤ x := by
    apply Nat.le_of_not_gt
    intro gt
    have bigger := Nat.mul_le_mul_right d (show x+1 ≤ q by omega)
    rw [Nat.succ_mul] at bigger
    omega
  change x-q = _
  symm
  apply Nat.div_eq_of_lt_le
  · rw [Nat.sub_mul]
    rw [Nat.succ_mul] at hi
    omega
  · rw [Nat.succ_mul,Nat.sub_mul]
    have bound := Nat.mul_le_mul_right d le
    omega

theorem update_eq {p b x : Nat} (hp : p ≤ 1000) (hb : b ≤ 1000) (hx : x ≤ cap)
    (ok : Bool) : update p b x ok = step p b x ok := by
  have bound := stake_bound hp hb
  have budget := Nat.mul_le_mul_left x bound
  cases ok with
  | true =>
    have f : factor p b true = scale + b*(1000-p) := by
      simp only [factor,if_true,Nat.mul_sub]
      have g := Nat.mul_le_mul_left b hp
      omega
    simp only [update,step,if_true,f,Nat.mul_add,← Nat.mul_assoc]
    rw [Nat.mul_comm x scale,Nat.mul_add_div (show 0 < scale by decide)]
  | false =>
    simp only [update,step,Bool.false_eq_true,if_false,factor,Nat.add_zero,
      Nat.mul_sub,← Nat.mul_assoc]
    rw [← Nat.mul_assoc] at budget
    rw [← loss_floor (show 0 < scale by decide) budget]
    exact (Nat.min_eq_right (Nat.le_trans (Nat.sub_le _ _) hx)).symm

theorem cutoff_safe {x a : Nat} (hx : x ≤ cap) (ha : a ≤ scale) :
    x*a < 2^63 :=
  Nat.lt_of_le_of_lt (Nat.mul_le_mul hx ha) (by decide)

def replay (d : Design) (bits : String) (w a : Nat) : Outcome := Id.run do
  let mut x := scale
  let mut y := scale
  let mut k := 0
  let mut n := 0
  let mut e := scale
  let mut prev := false
  for bit in bits.toList do
    let b := if n == 0 then d.first else if prev then d.yes else d.no
    prev := bit == '1'
    x := update d.p d.fixed x prev
    y := update d.p b y prev
    n := n+1
    if prev then k := k+1
    e := blend w x y
    if e ≥ (cap+a-1)/a then return ⟨1,n,k,e⟩
  return ⟨0,n,k,e⟩

def row (ns : List Nat) := String.intercalate " " (ns.map toString)

def generate : IO Unit := do
  let mut models := ""
  let mut csv := "design,bits,status,n,hits,alpha_ppm,e_ppm,valid,status2,n2,e2_ppm,merged_ppm,merged_valid\n"
  let mut expected := ""
  for (d,i) in grid.zipIdx do
    models := models ++ row [d.p,d.fixed,d.first,d.yes,d.no,d.weight,d.alpha,d.other,d.share] ++ "\n"
    let full := digits (if i == 0 then 10 else 6)
    let mut paths := ""
    let mut crossings := 0
    let mut payoff := 0
    let mut pooled := 0
    for (s,j) in (examples ++ full).zipIdx do
      let x := replay d s d.weight d.alpha
      let y := replay d s 0 d.other
      let z := blend d.share x.value y.value
      let line := row [x.status,x.count,x.hits,d.alpha,x.value,1,y.status,y.count,y.value,z,1]
      paths := paths ++ "0123456" ++ s ++ "\n"
      expected := expected ++ line ++ "\n"
      if j < examples.length then
        csv := csv ++ s!"{i},{s}," ++ line.replace " " "," ++ "\n"
      else
        crossings := crossings + x.status
        payoff := payoff + x.value
        pooled := pooled + z
    if d.p == 500 then
      unless crossings*scale ≤ d.alpha*full.length && payoff ≤ scale*full.length &&
          pooled ≤ scale*full.length do throw (IO.userError "null enumeration")
      IO.println s!"design {i} fair paths {full.length} crossings {crossings} sum_ppm {payoff} pooled_ppm {pooled}"
    IO.FS.writeFile s!"paths{i}" paths
  IO.FS.writeFile "models" models
  IO.FS.writeFile "expected" expected
  IO.FS.writeFile "martingales.csv" csv

end TestMartingales
#print axioms TestMartingales.stake_bound
#print axioms TestMartingales.product_bound
#print axioms TestMartingales.drift_identity
#print axioms TestMartingales.fair
#print axioms TestMartingales.conservative
#print axioms TestMartingales.conditional
#print axioms TestMartingales.mixture_step
#print axioms TestMartingales.stopped_bound
#print axioms TestMartingales.evalue
#print axioms TestMartingales.ville
#print axioms TestMartingales.merge_evalues
#print axioms TestMartingales.rounded_merge
#print axioms TestMartingales.blend_floor
#print axioms TestMartingales.blend_cap
#print axioms TestMartingales.merge_floor_sum
#print axioms TestMartingales.same_data_merge
#print axioms TestMartingales.dependent_product_counterexample
#print axioms TestMartingales.loss_floor
#print axioms TestMartingales.update_eq
#print axioms TestMartingales.cutoff_safe
