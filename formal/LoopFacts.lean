namespace LoopFacts

-- None denotes an unknown integer. A store can retain a fact only if
-- the new value agrees with it, including the zero-trip alternative.
def Holds (f : Option Int) (v : Int) : Prop := ∀ x, f = some x → v = x

def widen (old written : Option Int) : Option Int :=
  if old = written then old else none

theorem includesEntry (old written : Option Int) (v : Int) (h : Holds old v) :
    Holds (widen old written) v := by
  unfold widen
  split
  · exact h
  · simp [Holds]

theorem includesStore (old written : Option Int) (v : Int) (h : Holds written v) :
    Holds (widen old written) v := by
  unfold widen
  split
  · subst old; exact h
  · simp [Holds]

theorem stable (old written : Option Int) :
    widen (widen old written) written = widen old written := by
  by_cases h : old = written
  · simp [widen, h]
  · simp [widen, h]

-- Each iteration may skip the write, e.g. on a conditional continue.
inductive Reaches {α : Type} (initial : α) (step : α → α → Prop) : α → Prop where
  | entry : Reaches initial step initial
  | back {v w} : Reaches initial step v → step v w → Reaches initial step w

theorem allIterations (entry : Int) (f : Option Int) (step : Int → Int → Prop)
    (start : Holds f entry)
    (closed : ∀ v w, Holds f v → step v w → Holds f w)
    (v : Int) (reaches : Reaches entry step v) : Holds f v := by
  induction reaches with
  | entry => exact start
  | back _ edge ih => exact closed _ _ ih edge

theorem constantWrites (entry value : Int) (v : Int)
    (reach : Reaches entry (fun x y => y = x ∨ y = value) v) :
    Holds (widen (some entry) (some value)) v := by
  apply allIterations _ _ _ _ _ _ reach
  · exact includesEntry _ _ _ (by simp [Holds])
  · intro x y hx hy
    rcases hy with rfl | rfl
    · exact hx
    · exact includesStore _ _ _ (by simp [Holds])

-- Closed may-target relations cover copies across arbitrarily many back edges.
theorem copyClosure (edge : Nat → Nat → Prop) (targets : Nat → Nat → Prop)
    (closed : ∀ a b k, edge a b → targets a k → targets b k)
    (k : Nat) (a b : Nat) (start : targets a k)
    (path : Reaches a edge b) : targets b k := by
  induction path with
  | entry => exact start
  | back _ e ih => exact closed _ _ _ e ih

def rows : IO Unit := do
  for entry in [0,3,6] do
    for value in [0,3,6] do
      for trips in [0,1,2,5] do
        let last := if trips == 0 then entry else value
        let showFact := if widen (some entry) (some value) == some 0 then "E056" else "run"
        IO.println s!"{entry} {value} {trips} {last} {showFact}"

end LoopFacts
#print axioms LoopFacts.includesEntry
#print axioms LoopFacts.includesStore
#print axioms LoopFacts.stable
#print axioms LoopFacts.allIterations
#print axioms LoopFacts.constantWrites
#print axioms LoopFacts.copyClosure
