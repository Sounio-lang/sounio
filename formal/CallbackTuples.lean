namespace CallbackTuples

abbrev Read := Nat × Nat

def indices (owner : Nat) (events : List Read) : List Nat :=
  (events.filter (fun r => r.1 == owner)).map Prod.snd

def complete (owner width : Nat) (events : List Read) : Prop :=
  0 < width ∧ indices owner events = List.range width

theorem nested (owner other field : Nat) (before after : List Read)
    (ne : other ≠ owner) :
    indices owner (before ++ (other, field) :: after) =
      indices owner (before ++ after) := by
  simp [indices, List.filter_append, ne]

theorem usedExactlyOnce (owner width : Nat) (events : List Read)
    (ok : complete owner width events) (i : Nat) (inside : i < width) :
    (indices owner events).count i = 1 := by
  rw [ok.2]
  have once : ∀ xs : List Nat, xs.Nodup → i ∈ xs → xs.count i = 1 := by
    intro xs
    induction xs with
    | nil => simp
    | cons x xs ih =>
      intro h mem
      obtain ⟨absent, rest⟩ := List.nodup_cons.mp h
      rcases List.mem_cons.mp mem with eq | tail
      · subst x
        simp [List.count_eq_zero_of_not_mem absent]
      · have ne : x ≠ i := by intro eq; exact absent (eq ▸ tail)
        simp [ne, ih rest tail]
  exact once _ List.nodup_range (List.mem_range.mpr inside)

theorem outside (owner width : Nat) (events : List Read)
    (ok : complete owner width events) (i : Nat) (bound : width ≤ i) :
    i ∉ indices owner events := by
  rw [ok.2, List.mem_range]
  omega

theorem subtractInternal (owner width outer : Nat) (events : List Read)
    (ok : complete owner width events) :
    outer + (indices owner events).length - width = outer := by
  simp [ok.2]

theorem missing (owner width : Nat) (events : List Read)
    (i : Nat) (inside : i < width) (absent : i ∉ indices owner events) :
    ¬ complete owner width events := by
  intro ok
  exact absent (ok.2.symm ▸ List.mem_range.mpr inside)

def rows : IO Unit := do
  for a in [0,1,2] do
    for b in [0,1,2] do
      for c in [0,1,2] do
        let names := [a,b,c]
        let valid := names.count 0 == 1 && names.count 1 == 1 && names.count 2 == 1
        let result := 42 + 100 * (a+1) + 10 * (b+1) + (c+1)
        IO.println s!"{a} {b} {c} {valid} {result}"

end CallbackTuples
#print axioms CallbackTuples.nested
#print axioms CallbackTuples.usedExactlyOnce
#print axioms CallbackTuples.outside
#print axioms CallbackTuples.subtractInternal
#print axioms CallbackTuples.missing
