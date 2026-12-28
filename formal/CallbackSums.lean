import CallbackMatch

namespace CallbackSums
open CallbackMatch

-- The owner and the constructor together identify a tag.
abbrev Tag := Nat × Nat

structure Branch where
  tag : Option Tag
  guarded : Bool
  refutable : Bool
  counts : Arm

def matchesTag (b : Branch) (t : Tag) : Bool :=
  b.tag.isNone || b.tag == some t

def guarantees (b : Branch) (t : Tag) : Bool :=
  matchesTag b t && !b.guarded && !b.refutable

def covers (decl : List Tag) (bs : List Branch) : Bool :=
  decl.all fun t => bs.any fun b => guarantees b t

-- For a concrete evaluation, a guard or payload test can succeed or fail.
def selects (passes : Branch → Bool) (t : Tag) (b : Branch) : Bool :=
  matchesTag b t && ((!b.guarded && !b.refutable) || passes b)

theorem owner (b : Branch) (fromName tag other : Nat)
    (named : b.tag = some (fromName,tag)) (ne : fromName ≠ other) :
    guarantees b (other,tag) = false := by
  simp [guarantees, matchesTag, named, ne]

theorem guardAlone (b : Branch) (t : Tag) (h : b.guarded = true) :
    guarantees b t = false := by simp [guarantees,h]

theorem partialAlone (b : Branch) (t : Tag) (h : b.refutable = true) :
    guarantees b t = false := by simp [guarantees,h]

theorem guaranteedSelects (b : Branch) (t : Tag) (passes : Branch → Bool)
    (h : guarantees b t = true) : selects passes t b = true := by
  simp [guarantees] at h
  simp [selects, h.1.1, h.1.2, h.2]

theorem total (decl : List Tag) (bs : List Branch) (t : Tag)
    (passes : Branch → Bool) (mem : t ∈ decl) (ok : covers decl bs = true) :
    ∃ b, bs.find? (selects passes t) = some b := by
  obtain ⟨b, inside, h⟩ := List.any_eq_true.mp (List.all_eq_true.mp ok t mem)
  cases eq : bs.find? (selects passes t) with
  | some a => exact ⟨a,rfl⟩
  | none =>
    have failed := List.find?_eq_none.mp eq b inside
    simp [guaranteedSelects b t passes h] at failed

theorem totalOnce (decl : List Tag) (bs : List Branch) (t : Tag)
    (passes : Branch → Bool) (mem : t ∈ decl) (ok : covers decl bs = true)
    (subject common : Nat) (once : subject + common = 1)
    (cert : uniform (bs.map Branch.counts) common) :
    ∃ b, bs.find? (selects passes t) = some b ∧ subject + b.counts.bodyReads = 1 := by
  obtain ⟨b,h⟩ := total decl bs t passes mem ok
  have inside := List.mem_of_find?_eq_some h
  exact ⟨b,h, by rw [required cert _ (List.mem_map_of_mem inside), once]⟩

def rows : IO Unit := do
  for a in [0,1,2] do
    for b in [0,1,2] do
      let branch := fun (i mode : Nat) =>
        Branch.mk (some (0,i)) (mode == 1) (mode == 2) ⟨0,1⟩
      let valid := covers [(0,0),(0,1)] [branch 0 a,branch 1 b]
      IO.println s!"{a} {b} {valid}"

#print axioms owner
#print axioms guardAlone
#print axioms partialAlone
#print axioms guaranteedSelects
#print axioms total
#print axioms totalOnce
end CallbackSums
