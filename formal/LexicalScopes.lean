-- Counts for the type, loan and constant prefixes can differ. Every
-- lexical push nevertheless has to contribute a mark to each stack.
namespace LexicalScopes

structure Counts where
  types : Nat
  loans : Nat
  constants : Nat
  deriving DecidableEq

structure State where
  live : Counts
  marks : List Counts

def push (s : State) (body : Counts) : State := ⟨body, s.live :: s.marks⟩
def pop (s : State) : State :=
  match s.marks with
  | [] => s
  | m :: rest => ⟨m, rest⟩

theorem restore (s : State) (body : Counts) : pop (push s body) = s := rfl

def enter (s : State) : List Counts → State
  | [] => s
  | body :: more => enter (push s body) more

def leave (s : State) : Nat → State
  | 0 => s
  | n+1 => pop (leave s n)

theorem balance (s : State) (frames : List Counts) :
    leave (enter s frames) frames.length = s := by
  induction frames generalizing s with
  | nil => rfl
  | cons c cs ih => simp only [enter, List.length_cons, leave, ih, restore]

-- One lexical entry per value-producing initializer. Replaying
-- declarations to recover the result would visit the nested body again.
def visits : Nat → Nat
  | 0 => 2
  | n+1 => visits n + 1

theorem once (n : Nat) : visits n = n + 2 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [visits, ih]

variable {Row : Type}
abbrev Table (α : Type) := Nat → Option α

def restoreName (outer inner : Table Row) (name : Nat) : Table Row :=
  fun k => if k = name then outer k else inner k

theorem hidden (outer inner : Table Row) (name : Nat) :
    restoreName outer inner name name = outer name := by simp [restoreName]

theorem other (outer inner : Table Row) (name k : Nat) (h : k ≠ name) :
    restoreName outer inner name k = inner k := by simp [restoreName,h]

-- A block exports the tail evaluated in the inner table while restoring
-- the declaration hidden by that block. This includes an absent outer row.
def finish (outer inner : Table Row) (name : Nat) (tail : Table Row → Row) :=
  (tail inner, restoreName outer inner name)

theorem export_tail (outer inner : Table Row) (name : Nat) (tail : Table Row → Row) :
    (finish outer inner name tail).1 = tail inner ∧
    (finish outer inner name tail).2 name = outer name := by
  exact ⟨rfl, hidden outer inner name⟩

end LexicalScopes
#print axioms LexicalScopes.restore
#print axioms LexicalScopes.balance
#print axioms LexicalScopes.once
#print axioms LexicalScopes.hidden
#print axioms LexicalScopes.other
#print axioms LexicalScopes.export_tail

namespace LexicalScopes
def rows : IO Unit := do
  for n in [0, 1, 8, 32, 62, 63, 64, 65, 80, 96] do
    IO.println s!"{n} {visits n}"
end LexicalScopes
