namespace ConstHistory

abbrev Entry := String × Option Int
abbrev History := List Entry

def resolve (global : String → Option Int) (x : String) : History → Option Int
  | [] => global x
  | (name, value) :: rest => if name = x then value else resolve global x rest

variable (g : String → Option Int) (x : String) (h : History)

theorem newest (v : Option Int) : resolve g x ((x,v) :: h) = v := by
  simp [resolve]

theorem unknown (v : Int) :
    resolve (fun _ => some v) x ((x,none) :: h) = none := by
  simp [resolve]

theorem separate (extra : History) (fresh : ∀ e ∈ extra, e.1 ≠ x) :
    resolve g x (extra ++ h) = resolve g x h := by
  induction extra with
  | nil => rfl
  | cons e es ih =>
    have ne := fresh e (by simp)
    have rest : ∀ a ∈ es, a.1 ≠ x := fun a ha => fresh a (by simp [ha])
    rcases e with ⟨name,v⟩
    change name ≠ x at ne
    simp [resolve, ne, ih rest]

theorem restore (extra : History) :
    (extra ++ h).drop ((extra ++ h).length - h.length) = h := by
  simp

def rows : IO Unit := do
  for n in [0, 2, 63, 124, 125, 126, 127, 128, 129, 260, 513] do
    let older : History := (List.range n).map fun i => ("q" ++ toString i, some 1)
    for value in [0, 7] do
      let base : History := older ++ [("limit",some 5)]
      let inner : History := [("more",some 3), ("limit",some value)] ++ base
      let lookup := resolve (fun _ => none) "limit"
      let result := (lookup inner).getD (-1)
      let outer := (lookup (inner.drop (inner.length - base.length))).getD (-1)
      IO.println s!"{n} {value} {if result > 0 then toString (result + outer) else "E042"}"

end ConstHistory

#print axioms ConstHistory.newest
#print axioms ConstHistory.unknown
#print axioms ConstHistory.separate
#print axioms ConstHistory.restore

namespace ConstHistory
-- Newest first. Each entry carries its declaration's original position.
abbrev Change := Nat × Entry
def exported (start : Nat) (changes : List Change) : History :=
  (changes.filter fun e => e.1 < start).map Prod.snd

def collect (start : Nat) (changes : List Change) : List Change :=
  changes.foldl (fun acc e => if e.1 < start then e :: acc else acc) []

theorem reverse_collect (start : Nat) (changes : List Change) (acc : List Change) :
    changes.foldl (fun acc e => if e.1 < start then e :: acc else acc) acc =
    (changes.filter fun e => e.1 < start).reverse ++ acc := by
  induction changes generalizing acc with
  | nil => simp
  | cons a rest ih =>
    by_cases h : a.1 < start <;> simp [ih, h]

theorem replay (start : Nat) (changes : List Change) (base : History) :
    (collect start changes).foldl (fun acc e => e.2 :: acc) base =
    exported start changes ++ base := by
  have push (xs : List Change) (acc : History) :
      xs.foldl (fun acc e => e.2 :: acc) acc = xs.reverse.map Prod.snd ++ acc := by
    induction xs generalizing acc with
    | nil => rfl
    | cons a rest ih => simp [ih]
  simp [push, collect, reverse_collect, exported]

theorem discardLocal (start : Nat) (c : Change) (xs : List Change) (localPos : start ≤ c.1) :
    exported start (c :: xs) = exported start xs := by
  simp [exported, Nat.not_lt.mpr localPos]

theorem lastWrite (start pos : Nat) (outer : pos < start) (x : String) (value : Option Int)
    (xs : List Change) (base : History) (g : String → Option Int) :
    resolve g x (exported start ((pos,x,value) :: xs) ++ base) = value := by
  simp [exported, outer, resolve]
end ConstHistory

#print axioms ConstHistory.reverse_collect
#print axioms ConstHistory.replay
#print axioms ConstHistory.discardLocal
#print axioms ConstHistory.lastWrite

namespace ConstHistory

def join (old written : Option Int) : Option Int :=
  if old = written then written else none

theorem joinSound (old written : Option Int) (n : Int)
    (proved : join old written = some n) :
    old = some n ∧ written = some n := by
  unfold join at proved
  split at proved
  · subst old
    exact ⟨proved, proved⟩
  · contradiction

theorem joinSame (old : Option Int) : join old old = old := by simp [join]

end ConstHistory
#print axioms ConstHistory.joinSound
#print axioms ConstHistory.joinSame

namespace ConstHistory
-- The result for two unreachable arms is immaterial. Match the checker
-- which retains the right head until the dead continuation is discarded.
def merge (leftLive rightLive : Bool) (a b : Option Int) : Option Int :=
  if !leftLive then b else if !rightLive then a else join a b

theorem allReachable (l r : Bool) (a b : Option Int) (n : Int)
    (proved : merge l r a b = some n) :
    (l = true → a = some n) ∧ (r = true → b = some n) := by
  cases l <;> cases r <;> simp [merge] at *
  · exact proved
  · exact proved
  · exact joinSound a b n proved

theorem agreed (l r : Bool) (value : Option Int) :
    merge l r value value = value := by
  cases l <;> cases r <;> simp [merge, joinSame]
end ConstHistory
#print axioms ConstHistory.allReachable
#print axioms ConstHistory.agreed

namespace ConstHistory
-- none in the instruction list means preserve the input. At the join
-- none instead means no common integer was proved.
def matrix : IO Unit := do
  let choices : List (Option Int) := [none, some 0, some 3, some 6]
  let instruction := fun (v : Option Int) => (v.map toString).getD "keep"
  for d in [0, 3] do
    for left in choices do
      for right in choices do
        let a := left.getD d
        let b := right.getD d
        let result := merge true true (some a) (some b)
        let flag := a != 0
        let expected := if result == some 0 then "E056"
          else toString (12 / (if flag then a else b))
        IO.println s!"{d} {instruction left} {instruction right} {flag} {expected}"
end ConstHistory
