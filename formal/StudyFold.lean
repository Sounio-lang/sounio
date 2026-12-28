import OpenStudy

namespace StudyFold
open OpenStudy

-- The trace records packet references handed to the step, in order.
def scan (step : Int → Nat → Int) (acc : Int) : List Nat → Int × List Nat
  | [] => (acc,[])
  | p :: ps =>
    let rest := scan step (step acc p) ps
    (rest.1,p :: rest.2)

theorem ordered (step : Int → Nat → Int) (acc : Int) (ps : List Nat) :
    scan step acc ps = (ps.foldl step acc,ps) := by
  induction ps generalizing acc with
  | nil => rfl
  | cons p ps ih => simp [scan,ih]

theorem enqueue (step : Int → Nat → Int) (acc : Int) (ps : List Nat) (p : Nat) :
    scan step acc (ps ++ [p]) = (step (scan step acc ps).1 p,(scan step acc ps).2 ++ [p]) := by
  simp [ordered,List.foldl_append]

theorem no_revisit (step : Int → Nat → Int) (acc : Int) (ps : List Nat)
    (distinct : ps.Nodup) : (scan step acc ps).2.Nodup := by
  simpa [ordered] using distinct

theorem discharge (step : Int → Nat → Int) (acc : Int) (ps : List Nat)
    (r : Runtime) (arms : Arms) (p : Nat) (member : p ∈ ps) :
    p ∈ (scan step acc ps).2 ∧ consume r arms (some p) = some (select r p arms,none) := by
  exact ⟨by simpa [ordered] using member,rfl⟩

-- An append updates only the former tail and a fresh node. Zero is null.
structure Node where
  packet : Nat
  next : Nat

abbrev Heap := Nat → Node

inductive Chain (h : Heap) : Nat → Nat → List Nat → Prop where
  | empty : Chain h 0 0 []
  | last {p} : p ≠ 0 → (h p).next = 0 → Chain h p p [(h p).packet]
  | more {p t ps} : p ≠ 0 → p ≠ t → (h p).next ≠ 0 →
      Chain h (h p).next t ps → Chain h p t ((h p).packet :: ps)

def link (h : Heap) (tail fresh packet : Nat) : Heap := fun p =>
  if p = fresh then ⟨packet,0⟩
  else if p = tail ∧ tail ≠ 0 then ⟨(h p).packet,fresh⟩
  else h p

-- The allocator must return a node outside the existing chain.
def separate (h : Heap) (fresh : Nat) : Nat → List Nat → Prop
  | _, [] => True
  | p, _ :: ps => p ≠ fresh ∧ separate h fresh (h p).next ps

theorem linked {h : Heap} {p t : Nat} {ps : List Nat} (c : Chain h p t ps)
    (fresh packet : Nat) (nz : fresh ≠ 0)
    (unused : separate h fresh p ps) :
    Chain (link h t fresh packet) (if p = 0 then fresh else p) fresh (ps ++ [packet]) := by
  have singleton (tail : Nat) : Chain (link h tail fresh packet) fresh fresh [packet] := by
    simpa [link] using (Chain.last (h := link h tail fresh packet) nz (by simp [link]))
  induction c with
  | empty => simpa using singleton 0
  | @last p hp _ =>
    simp only [if_neg hp,List.cons_append,List.nil_append]
    simp only [separate] at unused
    have node : link h p fresh packet p = ⟨(h p).packet,fresh⟩ := by simp [link,unused.1,hp]
    simpa only [node] using (Chain.more hp (unused.1) (by rw [node];exact nz)
      (show Chain (link h p fresh packet) (link h p fresh packet p).next fresh [packet] by
        rw [node];exact singleton p))
  | @more p t ps hp ne hn _ ih =>
    simp only [separate] at unused
    have node : link h t fresh packet p = h p := by simp [link,unused.1,ne]
    specialize ih unused.2
    rw [if_neg hn] at ih
    simp only [if_neg hp,List.cons_append]
    simpa only [node] using (Chain.more hp (unused.1) (by rw [node];exact hn)
      (show Chain (link h t fresh packet) (link h t fresh packet p).next fresh (ps ++ [packet]) by
        rw [node];exact ih))

#print axioms linked
-- Fuel makes the concrete pointer walk total even on malformed heaps.
def walk (h : Heap) (step : Int → Nat → Int) :
    Nat → Nat → Int → Option (Int × List Nat)
  | 0, p, acc => if p = 0 then some (acc,[]) else none
  | n+1, p, acc =>
    if p = 0 then some (acc,[]) else
    (walk h step n (h p).next (step acc (h p).packet)).map
      fun (v,xs) => (v,(h p).packet :: xs)

theorem correspondence {h : Heap} {p t : Nat} {ps : List Nat}
    (c : Chain h p t ps) (step : Int → Nat → Int) (acc : Int) :
    walk h step ps.length p acc = some (scan step acc ps) := by
  induction c generalizing acc with
  | empty => rfl
  | last hp hn => simp [walk,hp,hn,scan]
  | more hp _ _ _ ih => simp [walk,hp,ih,scan]

#print axioms correspondence


-- The examples keep their intermediate arithmetic inside signed i64.
def update (acc v : Int) := (acc*13+v).tmod 1000003

def fixed_batch : IO Unit := IO.println ([(2*3 : Int),-2].foldl update 0)

def mixed : IO Unit := do
  let xs : List Int := [2*3,44+(9-3),44+68,0+68+1,0-1]
  IO.print "44 "
  for x in xs do IO.println x
  IO.println (xs.foldl update 7)
  IO.println (1+44+2)

def queue : IO Unit := do
  IO.println 17
  let mut acc := (17:Int)
  for i in [1:4098] do
    let v : Int := if 2*(i%8) ≤ 10 then i else -2
    IO.println v
    acc := update acc v
  IO.println acc

#print axioms ordered
#print axioms enqueue
#print axioms no_revisit
#print axioms discharge
end StudyFold
