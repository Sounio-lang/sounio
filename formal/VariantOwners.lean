namespace VariantOwners

structure Decl where
  owner : Nat
  tags : List Nat

inductive Qualifier where
  | bare
  | named (owner : Nat)
  | receiver

def resolve (subject receiver : Nat) : Qualifier → Nat
  | .bare => subject
  | .named owner => owner
  | .receiver => receiver

def accepts (d : Decl) (receiver : Nat) (q : Qualifier) (tag : Nat) : Bool :=
  resolve d.owner receiver q == d.owner && d.tags.contains tag

theorem exact (d : Decl) (receiver : Nat) (q : Qualifier) (tag : Nat) :
    accepts d receiver q tag = true ↔ resolve d.owner receiver q = d.owner ∧ tag ∈ d.tags := by
  simp [accepts]

theorem noCrossOwner (d : Decl) (receiver other tag : Nat) (h : other ≠ d.owner) :
    accepts d receiver (.named other) tag = false := by
  simp [accepts, resolve, h]

theorem receiverBound (d : Decl) (receiver tag : Nat) :
    accepts d receiver .receiver tag = true ↔ receiver = d.owner ∧ tag ∈ d.tags := by
  exact exact d receiver .receiver tag

theorem noInventedTag (d : Decl) (receiver tag : Nat) (q : Qualifier)
    (h : tag ∉ d.tags) : accepts d receiver q tag = false := by
  simp [accepts,h]

theorem bare (d : Decl) (receiver tag : Nat) :
    accepts d receiver .bare tag = true ↔ tag ∈ d.tags := by
  simp [accepts,resolve]

-- The origin is a lookup in the compiler's specialization registry.
-- An unrelated name cannot be justified by similar spelling.
def sameOwner (concrete : Nat) (origin : Option Nat) (owner : Nat) : Bool :=
  owner == concrete || origin == some owner

theorem registered (concrete template : Nat) :
    sameOwner concrete (some template) template = true := by simp [sameOwner]

theorem unrelated (concrete owner : Nat) (origin : Option Nat)
    (direct : owner ≠ concrete) (absent : origin ≠ some owner) :
    sameOwner concrete origin owner = false := by
  simp [sameOwner,direct,absent]

def integerTag (declared : Bool) (fields bindings : Nat) : Bool :=
  declared && fields == 0 && bindings == 0

theorem integerNoPayload (declared : Bool) (fields bindings : Nat)
    (admitted : integerTag declared fields bindings = true) :
    declared = true ∧ fields = 0 ∧ bindings = 0 := by
  simpa [integerTag, and_assoc] using admitted

-- Two enums share both tags. The third tag exists in neither.
def rows : IO Unit := do
  for subject in [0,1] do
    for owner in [0,1] do
      for tag in [0,1,2] do
        let valid := accepts ⟨subject,[0,1]⟩ subject (.named owner) tag
        IO.println s!"{subject} {owner} {tag} {valid}"

#print axioms registered
#print axioms unrelated
#print axioms integerNoPayload
#print axioms exact
#print axioms noCrossOwner
#print axioms receiverBound
#print axioms noInventedTag
#print axioms bare
end VariantOwners
