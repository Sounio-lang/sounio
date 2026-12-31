import Init

namespace WorkerGroup

inductive Message where
  | scalar (value : Int)
  | packet (tag value : Int)
  deriving DecidableEq

def encode : Message → List Int
  | .scalar x => [x]
  | .packet tag x => [tag,x]

def read (packet : Bool) (xs : List Int) : Option Message :=
  match packet, xs with
  | false, [x] => some (.scalar x)
  | true, [tag, x] => some (.packet tag x)
  | _, _ => none

def indexed : Message → Bool
  | .packet .. => true
  | _ => false

theorem roundtrip (x : Message) : read (indexed x) (encode x) = some x := by
  cases x <;> rfl

theorem noPartial (xs : List Int) (h : xs.length < 2) : read true xs = none := by
  match xs with
  | [] | [_] => rfl
  | _ :: _ :: _ => simp at h; omega

def collect (pending : List (Option Message)) (done : List Message) : Option (List Message) :=
  match pending with
  | [] => some done
  | none :: _ => none
  | some x :: rest => collect rest (x :: done)

theorem ordered (pending done : List Message) :
    collect (pending.map some) done = some (pending.reverse ++ done) := by
  induction pending generalizing done with
  | nil => rfl
  | cons x xs ih => simp [collect, ih]

theorem complete (children : List Message) (localValue : Message) :
    collect (children.reverse.map some) [localValue] = some (children ++ [localValue]) := by
  rw [ordered, List.reverse_reverse]

theorem noPublish (pending : List (Option Message)) (done : List Message)
    (failed : none ∈ pending) : collect pending done = none := by
  induction pending generalizing done with
  | nil => simp at failed
  | cons x xs ih =>
    cases x with
    | none => rfl
    | some m => exact ih _ (by simpa using failed)

def fixture (n : Nat) : Nat :=
  let first := if n > 10000 then 0 else if 2*n > 10 then 6 else 2*n
  ((first * 100 + 2) * 100 + 8) * 100 + 9

def verify (path : String) : IO Unit := do
  let expected := String.intercalate " " ([5,6,10001].map fun n => toString (fixture n))
  if (← IO.FS.readFile path) != expected ++ "\n" then throw (IO.userError "wrong ordered packet or charge")
  IO.println "Lean verified three groups of four ordered results"

inductive Outcome where
  | joined (values : List Message)
  | cancelled
  | expired
  | unavailable
  deriving DecidableEq

def dispatch (cancel : Bool) (budget : Int) (timedOut : Bool)
    (responses : List (Option Message)) : Outcome :=
  if cancel then .cancelled
  else if budget < 0 ∨ budget > 2147483647 then .unavailable
  else if budget = 0 ∨ timedOut then .expired
  else match collect responses [] with
       | none => .unavailable
       | some values => .joined values

theorem joinedOnlyComplete (cancel : Bool) (budget : Int) (late : Bool)
    (responses : List (Option Message)) (values : List Message)
    (ok : dispatch cancel budget late responses = .joined values) :
    cancel = false ∧ 0 < budget ∧ budget ≤ 2147483647 ∧ late = false ∧
      none ∉ responses ∧ collect responses [] = some values := by
  unfold dispatch at ok
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  rename_i ys eq
  have good : none ∉ responses := by
    intro h
    rw [noPublish responses [] h] at eq
    contradiction
  grind

-- Cleanup is a reverse walk over the unjoined prefix. Handles already
-- reaped on the success path never occur again when handles are unique.
theorem distinctCleanup (pending reaped : List Nat)
    (unique : (pending ++ reaped).Nodup) {pid : Nat} (h : pid ∈ pending.reverse) :
    pid ∉ reaped := by
  have member := List.mem_reverse.mp h
  exact fun hm => (List.nodup_append.mp unique).2.2 _ member _ hm rfl

end WorkerGroup

#print axioms WorkerGroup.roundtrip
#print axioms WorkerGroup.noPartial
#print axioms WorkerGroup.ordered
#print axioms WorkerGroup.complete
#print axioms WorkerGroup.noPublish
#print axioms WorkerGroup.joinedOnlyComplete
#print axioms WorkerGroup.distinctCleanup
