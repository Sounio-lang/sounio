namespace PossibleTargets

abbrev State := Nat → Int

def assign (s : State) (dst : Nat) (v : Int) : State :=
  fun k => if k = dst then v else s k

def weak (old : Option Int) (written : Int) : Option Int :=
  if old = some written then old else none

theorem weakSound (s : State) (dst k : Nat) (v n : Int)
    (h : weak (some (s k)) v = some n) : assign s dst v k = n := by
  unfold weak at h
  split at h
  · rename_i same
    simp at same h
    simp [assign, same, ← h]
  · contradiction

theorem readSelected (s : State) (dst : Nat) (v : Int) :
    assign s dst v dst = v := by simp [assign]

theorem unaffected (s : State) (possible : List Nat) (dst k : Nat) (v : Int)
    (member : dst ∈ possible) (outside : k ∉ possible) :
    assign s dst v k = s k := by
  have ne : k ≠ dst := by intro heq; exact outside (heq.symm ▸ member)
  simp [assign, ne]

abbrev Targets := List (Option Nat)
def add (xs : Targets) (d : Option Nat) := if d ∈ xs then xs else d :: xs

theorem memberAdd (xs : Targets) (d k : Option Nat) :
    k ∈ add xs d ↔ k = d ∨ k ∈ xs := by
  by_cases h : d ∈ xs
  · simp [add, h]
    intro eq
    exact eq.symm ▸ h
  · simp [add, h]

theorem memberUnion (xs ys : Targets) (d : Option Nat) :
    d ∈ ys.foldl add xs ↔ d ∈ xs ∨ d ∈ ys := by
  induction ys generalizing xs with
  | nil => simp
  | cons y ys ih =>
    simp only [List.foldl_cons, ih, memberAdd, List.mem_cons]
    constructor
    · rintro ((a | b) | c)
      · exact Or.inr (Or.inl a)
      · exact Or.inl b
      · exact Or.inr (Or.inr c)
    · rintro (a | b | c)
      · exact Or.inl (Or.inr a)
      · exact Or.inl (Or.inl b)
      · exact Or.inr c

theorem unknownNotSingleton (xs : Targets) (k : Nat) :
    add xs none ≠ [some k] := by
  intro eq
  have h := (memberAdd xs none none).mpr (Or.inl rfl)
  simp [eq] at h

def rows : IO Unit := do
  for flag in [false,true] do
    for x in [0,3] do
      for y in [0,6] do
        for v in [0,3] do
          let init : State := fun k => if k == 0 then x else y
          let dst := if flag then 1 else 0
          let after := assign init dst v
          IO.println s!"{flag} {x} {y} {v} {after 0} {after 1} {if after dst == 0 then "E056" else toString (12 / after dst)}"

-- Witnesses denote reference values. Slots can be reused after a pop,
-- so freshness applies to the supply, independently of local positions.
structure Ref where
  stamp : Nat
  dest : Nat

def Represents (env : Nat → Nat) (r : Ref) : Prop := env r.stamp = r.dest

theorem sameWitnessRead (env : Nat → Nat) (r a : Ref)
    (hr : Represents env r) (ha : Represents env a) (same : a.stamp = r.stamp)
    (s : State) (v : Int) : assign s r.dest v a.dest = v := by
  have eq : a.dest = r.dest := ha.symm.trans ((congrArg env same).trans hr)
  rw [eq, readSelected]

theorem indirectRead (env : Nat → Nat) (r a : Ref) (alts : List Ref)
    (hr : Represents env r) (ha : Represents env a) (mem : a ∈ alts)
    (agree : ∀ b ∈ alts, b.stamp = r.stamp) (s : State) (v : Int) :
    assign s r.dest v a.dest = v :=
  sameWitnessRead env r a hr ha (agree a mem) s v

theorem extendPreserves (env : Nat → Nat) (r : Ref) (next dst : Nat)
    (hr : Represents env r) (older : r.stamp < next) :
    Represents (fun k => if k = next then dst else env k) r := by
  simp [Represents, Nat.ne_of_lt older, show env r.stamp = r.dest from hr]

theorem noReuse (old next issued : Nat) (past : old < next) :
    old ≠ next + issued := Nat.ne_of_lt (Nat.lt_of_lt_of_le past (Nat.le_add_right _ _))

end PossibleTargets
#print axioms PossibleTargets.weakSound
#print axioms PossibleTargets.readSelected
#print axioms PossibleTargets.unaffected
#print axioms PossibleTargets.memberAdd
#print axioms PossibleTargets.memberUnion
#print axioms PossibleTargets.unknownNotSingleton
#print axioms PossibleTargets.sameWitnessRead
#print axioms PossibleTargets.indirectRead
#print axioms PossibleTargets.extendPreserves
#print axioms PossibleTargets.noReuse
