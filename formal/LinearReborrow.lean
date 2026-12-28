-- Access to an owned field of a borrowed product. The automatic shared
-- view applies to ordinary reads. An explicit borrow is a single layer.
namespace LinearReborrow

inductive Access where
  | shared | exclusive
  deriving DecidableEq, Repr

inductive Use where
  | implicitRead | read | write | take
  deriving DecidableEq, Repr

def project (parent : Access) : Use → Option Access
  | .implicitRead | .read => some .shared
  | .write => if parent = .exclusive then some .exclusive else none
  | .take => none

def follow (parent : Access) : List Use → Option Access
  | [] => some parent
  | u :: rest => (project parent u).bind (fun p => follow p rest)

theorem exclusive_iff (parent : Access) (steps : List Use) :
    follow parent steps = some .exclusive ↔
      parent = .exclusive ∧ ∀ u ∈ steps, u = .write := by
  induction steps generalizing parent with
  | nil => simp [follow]
  | cons u rest ih =>
    cases u <;> cases parent <;> simp [follow, project, ih]

theorem no_upgrade (steps : List Use) :
    follow .shared steps ≠ some .exclusive := by
  simp [exclusive_iff]

theorem no_take (parent : Access) (steps : List Use) (h : Use.take ∈ steps) :
    follow parent steps = none := by
  induction steps generalizing parent with
  | nil => simp at h
  | cons u rest ih =>
    rcases List.mem_cons.mp h with rfl | mem
    · simp [follow, project]
    · cases u <;> cases parent <;> simp [follow, project, ih _ mem]

-- The unary operator marks exactly its operand, one level deeper.
def mark (request : Access) (outer : Nat) : Int :=
  match request with
  | .shared => (outer : Int) + 1
  | .exclusive => -((outer : Int) + 1)

theorem signed_depth (outer current : Nat) (parent request : Access) :
    (mark request outer = (current : Int) ∨
     (mark request outer = -(current : Int) ∧ parent = .exclusive)) ↔
    current = outer + 1 ∧ (request = .shared ∨ parent = .exclusive) := by
  cases parent <;> cases request <;> simp [mark] <;> omega

def rows : IO Unit := do
  for parent in [Access.shared, .exclusive] do
    for op in [Use.implicitRead, .read, .write, .take] do
      let result := match project parent op with
        | some .shared => "4242"
        | some .exclusive => "2727"
        | none => if op = Use.write then "E267" else "E009"
      IO.println s!"{decide (parent = .exclusive)} {repr op} {result}"
end LinearReborrow
#print axioms LinearReborrow.exclusive_iff
#print axioms LinearReborrow.no_upgrade
#print axioms LinearReborrow.no_take
#print axioms LinearReborrow.signed_depth
