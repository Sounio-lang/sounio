import TestMartingales

namespace PredictableEvidence
open TestMartingales

-- A policy can only inspect a prefix. A revealed outcome is indexed
-- by both the history and the previously committed decision.
structure History where
  origin : Nat
  bits : List Bool

structure Stake (h : History) where
  bet : Nat
  bounded : bet ≤ 1000

structure Reveal {h : History} (s : Stake h) where
  bit : Bool

def advance (h : History) (s : Stake h) (o : Reveal s) : History :=
  ⟨h.origin,h.bits ++ [o.bit]⟩

theorem extends_once (h : History) (s : Stake h) (o : Reveal s) :
    (advance h s o).origin = h.origin ∧ (advance h s o).bits.length = h.bits.length+1 ∧
    (advance h s o).bits.take h.bits.length = h.bits := by
  simp [advance]

def atTime (study t : Nat) (xs : List Bool) : History := ⟨study,xs.take t⟩

theorem predictable (choose : (h : History) → Stake h) (study t : Nat)
    (xs ys : List Bool) (same : xs.take t = ys.take t) :
    (choose (atTime study t xs)).bet = (choose (atTime study t ys)).bet := by
  unfold atTime
  rw [same]

theorem no_lookahead (choose : (h : History) → Stake h) (study : Nat) (xs : List Bool) :
    (choose (atTime study xs.length (xs ++ [true]))).bet =
    (choose (atTime study xs.length (xs ++ [false]))).bet := by
  apply predictable
  simp

theorem blend_stake_bound {w x y : Nat} (hw : w ≤ 1000) (hx : x ≤ 1000) (hy : y ≤ 1000) :
    blend w x y ≤ 1000 := by
  have h := Nat.add_le_add (Nat.mul_le_mul_left w hx) (Nat.mul_le_mul_left (1000-w) hy)
  rw [← Nat.add_mul,Nat.add_sub_of_le hw] at h
  have m := Nat.le_trans (blend_floor w x y) h
  omega

theorem round_valid {p u v : Nat} (hp : p ≤ 1000) (h : History) (b : Stake h)
    (null : u*1000 ≤ (u+v)*p) (x : Nat) :
    u*step p b.bet x true + v*step p b.bet x false ≤ (u+v)*x :=
  conditional hp b.bounded null x

-- Using the new outcome to select today's stake would give 1.25
-- in expectation at a fair coin null, even for two individually legal bets.
theorem hindsight_fails :
    step 500 1000 scale true + step 500 0 scale false > 2*scale := by decide

theorem rebalanced {v : Nat} (hv : v ≤ 1000) (w x y : Nat) :
    capital v (blend w x y) (blend w x y) ≤ capital w x y := by
  unfold capital
  rw [← Nat.add_mul,Nat.add_sub_of_le hv,Nat.mul_comm 1000]
  exact blend_floor w x y

-- Arbitrary finite binary tree, with extra nodes for switching strategy.
-- Parameters p,a remain fixed. Indices are history, current weight,
-- component wealths, total mass, aggregate payoff and crossing mass.
inductive Chain (p a : Nat) : History → Nat → Nat → Nat → Nat → Nat → Nat → Prop where
  | pause (s : History) (w x y m : Nat) (under : blend w x y*a < cap) :
      Chain p a s w x y m (m*blend w x y) 0
  | stop (s : History) (w x y m : Nat) (over : cap ≤ blend w x y*a) :
      Chain p a s w x y m (m*blend w x y) m
  | switch {s : History} {w x y m e r v : Nat} (hv : v ≤ 1000)
      (under : blend w x y*a < cap)
      (next : Chain p a s v (blend w x y) (blend w x y) m e r) :
      Chain p a s w x y m e r
  | sample {s : History} {w x y u v l r i j : Nat}
      (b c : Stake s) (under : blend w x y*a < cap) (null : u*1000 ≤ (u+v)*p)
      (yes : Chain p a (advance s b ⟨true⟩) w (step p b.bet x true) (step p c.bet y true) u l i)
      (no : Chain p a (advance s b ⟨false⟩) w (step p b.bet x false) (step p c.bet y false) v r j) :
      Chain p a s w x y (u+v) (l+r) (i+j)

theorem chain_bound {s : History} {p a w x y m e hit : Nat} (hp : p ≤ 1000)
    (run : Chain p a s w x y m e hit) :
    e*1000 ≤ m*capital w x y ∧ hit*cap ≤ e*a := by
  induction run with
  | pause s w x y m _ =>
    rw [Nat.mul_assoc]
    exact ⟨Nat.mul_le_mul_left _ (blend_floor w x y),by simp⟩
  | stop s w x y m over =>
    rw [Nat.mul_assoc,Nat.mul_assoc m (blend w x y) a]
    exact ⟨Nat.mul_le_mul_left _ (blend_floor w x y),Nat.mul_le_mul_left _ over⟩
  | switch hv _ _ ih =>
    exact ⟨Nat.le_trans ih.1 (Nat.mul_le_mul_left _ (rebalanced hv _ _ _)),ih.2⟩
  | sample b c _ null _ _ l r =>
    simp only [Nat.add_mul]
    exact ⟨Nat.le_trans (Nat.add_le_add l.1 r.1) (by
      rw [← Nat.add_mul]
      exact mixture_step hp b.bounded c.bounded null _ _ _), Nat.add_le_add l.2 r.2⟩

theorem sequential_evalue {s : History} {p a w m e hit : Nat} (hp : p ≤ 1000)
    (hw : w ≤ 1000) (run : Chain p a s w scale scale m e hit) : e ≤ m*scale := by
  have h := (chain_bound hp run).1
  unfold capital at h
  rw [← Nat.add_mul,Nat.add_sub_of_le hw,Nat.mul_comm 1000,← Nat.mul_assoc] at h
  omega

theorem sequential_ville {s : History} {p a w m e hit : Nat} (hp : p ≤ 1000)
    (hw : w ≤ 1000) (run : Chain p a s w scale scale m e hit) : hit*scale ≤ m*a := by
  have h := Nat.le_trans (chain_bound hp run).2
    (Nat.mul_le_mul_right a (sequential_evalue hp hw run))
  apply Nat.le_of_mul_le_mul_right _ (show 0 < scale by decide)
  rw [Nat.mul_assoc,Nat.mul_right_comm m]
  exact h

-- Replay the fixture as list splits. A stage restarts the component
-- strategies but carries the reported wealth, time and successes.
structure Config where
  p : Nat
  alpha : Nat
  cut : Nat
  low : Nat
  high : Nat
  weight : Nat
  n : Nat
  m : Nat

def casesGrid : List Config := [
  ⟨500,50000,600,200,900,400,4,20⟩,
  ⟨500,900000,0,1000,0,1000,1,1⟩,
  ⟨500,500000,1000,0,1000,0,2,3⟩,
  ⟨1,1,700,900,900,1,6,19998⟩,
  ⟨999,999999,400,500,100,600,8,2⟩,
  ⟨720,100000,500,0,800,750,1,2⟩]

structure Snapshot where
  seen : List Bool := []
  left : List Bool
  wealth : Nat := scale
  deriving Inhabited

def reached (d : Config) (s : Snapshot) : Bool := decide (s.wealth ≥ (cap+d.alpha-1)/d.alpha)

def nextBet (xs : List Bool) : Nat :=
  match xs with
  | [] => 500
  | true::_ => 1000
  | false::_ => 100

def countOnes (s : Snapshot) := (s.seen.filter id).length

def single (d : Config) (s : Snapshot) (b : Nat) : Snapshot :=
  match s.left with
  | [] => s
  | x::xs => if reached d s then s else
    ⟨x::s.seen,xs,update d.p b s.wealth x⟩

def stage (d : Config) (s : Snapshot) (length fixedWeight : Nat) : Snapshot := Id.run do
  let mut a := s.wealth
  let mut b := s.wealth
  let mut localSeen := []
  let mut state := s
  for x in s.left.take length do
    if reached d state then break
    a := update d.p 800 a x
    b := update d.p (nextBet localSeen) b x
    localSeen := x::localSeen
    state := ⟨x::state.seen,state.left.drop 1,blend fixedWeight a b⟩
  return state

def replayPath (d : Config) (bits : String) : List Nat :=
  let initial : Snapshot := {left := bits.toList.map (· == '1')}
  let s := single d initial 500
  let freq := if s.seen.isEmpty || countOnes s * 1000 < s.seen.length*d.cut then d.low else d.high
  let bet := blend d.weight (nextBet s.seen) freq
  let middle := stage d (single d s bet) d.n 600
  let last := nextBet middle.seen
  let result := stage d (single d middle last) d.m 250
  [500,bet,last,middle.seen.length,countOnes middle,(reached d middle).toNat,
    (reached d result).toNat,result.seen.length,countOnes result,d.alpha,result.wealth,1]

def generate : IO Unit := do
  let mut models := ""
  let mut csv := "design,bits,b0,b1,b2,intermediate_n,intermediate_hits,intermediate_status,status,n,hits,alpha_ppm,e_ppm,valid\n"
  let mut expected := ""
  for (d,i) in casesGrid.zipIdx do
    models := models ++ row [d.p,d.alpha,d.cut,d.low,d.high,d.weight,d.n,d.m] ++ "\n"
    let full := digits (if i == 0 then 10 else 6)
    let mut paths := ""
    let mut crossings := 0
    let mut payoff := 0
    for (s,j) in (examples ++ full).zipIdx do
      let v := replayPath d s
      let line := row v
      paths := paths ++ "0123456" ++ s ++ "\n"
      expected := expected ++ line ++ "\n"
      if j < examples.length then
        csv := csv ++ s!"{i},{s}," ++ line.replace " " "," ++ "\n"
      else
        crossings := crossings + v[6]!
        payoff := payoff + v[10]!
    if d.p == 500 then
      unless crossings*scale ≤ d.alpha*full.length && payoff ≤ scale*full.length do
        throw (IO.userError "conditional null enumeration")
      IO.println s!"design {i} fair paths {full.length} crossings {crossings} sum_ppm {payoff}"
    IO.FS.writeFile s!"paths{i}" paths
  IO.FS.writeFile "models" models
  IO.FS.writeFile "expected" expected
  IO.FS.writeFile "filtrations.csv" csv

-- Successive segments are cuts of one stream. Advancing by actual
-- consumption preserves the unread suffix even if the file ends early.
theorem segment_split (xs : List Bool) (n m : Nat) :
    xs.take n ++ (xs.drop n).take m = xs.take (n+m) ∧
    (xs.drop n).drop m = xs.drop (n+m) := by
  constructor
  · induction n generalizing xs with
    | zero => simp
    | succ n ih =>
      cases xs with
      | nil => simp
      | cons x xs => simp [Nat.succ_add,ih]
  · exact List.drop_drop

theorem cursor_bound (xs : List Bool) (n : Nat) :
    (xs.take n).length + (xs.drop n).length = xs.length := by
  rw [← List.length_append,List.take_append_drop]

def frequency (h : History) (cut low high : Nat) (lo : low ≤ 1000) (hi : high ≤ 1000) :
    Stake h :=
  if h.bits.isEmpty || (h.bits.filter id).length*1000 < h.bits.length*cut then
    ⟨low,lo⟩ else ⟨high,hi⟩

def mix {h : History} (x y : Stake h) (w : Nat) (hw : w ≤ 1000) : Stake h :=
  ⟨blend w x.bet y.bet,blend_stake_bound hw x.bounded y.bounded⟩

theorem frequency_predictable (study t cut low high : Nat) (lo : low ≤ 1000)
    (hi : high ≤ 1000) (xs ys : List Bool) (same : xs.take t = ys.take t) :
    (frequency (atTime study t xs) cut low high lo hi).bet =
      (frequency (atTime study t ys) cut low high lo hi).bet :=
  predictable (fun h => frequency h cut low high lo hi) _ _ _ _ same

end PredictableEvidence
#print axioms PredictableEvidence.extends_once
#print axioms PredictableEvidence.predictable
#print axioms PredictableEvidence.no_lookahead
#print axioms PredictableEvidence.blend_stake_bound
#print axioms PredictableEvidence.round_valid
#print axioms PredictableEvidence.hindsight_fails
#print axioms PredictableEvidence.rebalanced
#print axioms PredictableEvidence.chain_bound
#print axioms PredictableEvidence.sequential_evalue
#print axioms PredictableEvidence.sequential_ville
#print axioms PredictableEvidence.segment_split
#print axioms PredictableEvidence.cursor_bound
#print axioms PredictableEvidence.frequency_predictable
