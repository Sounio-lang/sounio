import CallbackLocals

namespace CallbackRecords

abbrev Event := Nat × Nat

def selectors (owner : Nat) (events : List Event) : List Nat :=
  (events.filter (fun e => e.1 == owner)).map Prod.snd

theorem isolated (owner other field : Nat) (events : List Event) (ne : other ≠ owner) :
    selectors owner ((other, field) :: events) = selectors owner events := by
  simp [selectors, ne]

def accepts (decl reads : List Nat) : Prop :=
  (∀ x ∈ decl, reads.count x = 1) ∧ reads.length = decl.length

theorem exact (decl reads : List Nat) (unique : decl.Nodup) :
    accepts decl reads ↔ List.Perm decl reads := by
  constructor
  · intro h
    exact CallbackLocals.noExtra decl reads unique h.1 h.2
  · intro p
    refine ⟨?_, p.length_eq.symm⟩
    intro x mem
    rw [← p.count_eq x]
    rw [unique.count, if_pos mem]

theorem noRepeat (decl reads : List Nat) (unique : decl.Nodup)
    (ok : accepts decl reads) : reads.Nodup :=
  ((exact decl reads unique).mp ok).nodup_iff.mp unique

theorem noLoss (decl reads : List Nat) (ok : accepts decl reads) (x : Nat)
    (mem : x ∈ decl) : x ∈ reads :=
  List.count_pos_iff.mp (by rw [ok.1 x mem]; decide)

def rows : IO Unit := do
  for a in [0,1,2] do
    for b in [0,1,2] do
      for c in [0,1,2] do
        let xs := [a,b,c]
        let valid := [0,1,2].all (fun x => xs.count x == 1)
        IO.println s!"{a} {b} {c} {valid} {42 + 100*(a+1) + 10*(b+1) + c+1}"

#print axioms isolated
#print axioms exact
#print axioms noRepeat
#print axioms noLoss
end CallbackRecords
