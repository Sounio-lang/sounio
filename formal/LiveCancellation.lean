import WorkerGroup
open WorkerGroup

namespace LiveCancellation

-- Revents are the high 16 bits of the first Linux pollfd word.
-- 0x28 = POLLERR | POLLNVAL. 0x11 = POLLIN | POLLHUP.
inductive Signal where
  | quiet | stop | invalid
  deriving DecidableEq

def signal (flags : Nat) : Signal :=
  if flags &&& 40 != 0 then .invalid
  else if flags &&& 17 != 0 then .stop
  else .quiet

def decidePoll (flags : Nat) (next : Outcome) : Outcome :=
  match signal flags with
  | .quiet => next
  | .stop => .cancelled
  | .invalid => .unavailable

theorem invalidPriority (flags : Nat) (bad : flags &&& 40 ≠ 0) (next : Outcome) :
    decidePoll flags next = .unavailable := by
  simp [decidePoll, signal, bad]

theorem stopPriority (flags : Nat) (valid : flags &&& 40 = 0)
    (stop : flags &&& 17 ≠ 0) (xs : List Message) :
    decidePoll flags (.joined xs) = .cancelled := by
  simp [decidePoll, signal, valid, stop]

def supervise : List Nat → Outcome → Outcome
  | [], result => result
  | x :: xs, result => decidePoll x (supervise xs result)

theorem publication (polls : List Nat) (result : Outcome) (xs : List Message) :
    supervise polls result = .joined xs ↔
    result = .joined xs ∧ ∀ x ∈ polls, signal x = .quiet := by
  induction polls with
  | nil => simp [supervise]
  | cons f fs ih =>
    cases h : signal f <;> simp [supervise, decidePoll, h, ih] <;> grind

theorem completePublication (polls : List Nat) (budget : Int)
    (late : Bool) (responses : List (Option Message)) (xs : List Message)
    (ok : supervise polls (dispatch false budget late responses) = .joined xs) :
    none ∉ responses ∧ (∀ f ∈ polls, signal f = .quiet) := by
  have h := (publication _ _ _).mp ok
  exact ⟨(joinedOnlyComplete _ _ _ _ _ h.1).2.2.2.2.1,h.2⟩

#print axioms invalidPriority
#print axioms stopPriority
#print axioms publication
#print axioms completePublication

-- Linux poll takes milliseconds. ppoll takes a normalized timespec.
def timeoutParts (ms : Nat) : Nat × Nat := (ms/1000, ms%1000 * 1000000)

theorem normalized (ms : Nat) (bound : ms ≤ 2147483647) :
    (timeoutParts ms).1 ≤ 2147483 ∧ (timeoutParts ms).2 < 1000000000 := by
  unfold timeoutParts
  simp only
  omega

theorem sameBudget (ms : Nat) :
    (timeoutParts ms).1 * 1000000000 + (timeoutParts ms).2 = ms * 1000000 := by
  unfold timeoutParts
  simp only
  omega

theorem retryDeadline (deadline before after : Nat)
    (monotone : before ≤ after) (live : after < deadline) :
    deadline - after ≤ deadline - before ∧
    after * 1000000 + (timeoutParts (deadline - after)).1 * 1000000000 +
      (timeoutParts (deadline - after)).2 = deadline * 1000000 := by
  have h := sameBudget (deadline - after)
  omega

-- Compare the ordered group, budget edges and failure handlers against
-- the same decision functions on both native architectures.
-- Children are collected in reverse launch order. Here the packet
-- label denotes the fixture's study, abstracting the native tag layout.
def pending : List (Option Message) :=
  [some (.scalar (3*3)), some (.packet 202 (2*5))]

def report : Outcome → Int
  | .joined [.packet 202 a, .scalar b] => 100*a+b
  | .joined _ => -9
  | .cancelled => -2
  | .expired => -1
  | .unavailable => -3

-- Preflight runs before a zero deadline can expire. No worker response
-- can affect the outcome at that boundary.
theorem zeroBudget (flags : Nat) (late : Bool) (responses : List (Option Message)) :
    decidePoll flags (dispatch false 0 late responses) =
      match signal flags with
      | .quiet => .expired
      | .stop => .cancelled
      | .invalid => .unavailable := by
  cases h : signal flags <;> simp [decidePoll, h, dispatch]

#print axioms zeroBudget

def generate : IO Unit := do
  let budgets : List Int := [5000,0,5000,-1]
  let answers := budgets.zipWith (fun b c => report (dispatch c b false pending))
    [false,false,true,false]
  IO.FS.writeFile "deadline.expected" (String.intercalate " " (answers.map toString) ++ "\n")
  let polls := [0,1,16,32].map fun f => report (decidePoll f (dispatch false 5000 false pending))
  IO.FS.writeFile "poll.expected" (String.intercalate " " (polls.map toString) ++ "\n")
  let immediate := [0,1,16,32].map fun f => report (decidePoll f (dispatch false 0 false pending))
  IO.FS.writeFile "instant.expected" (String.intercalate " " (immediate.map toString) ++ "\n")
  let ordered := [5,6,10001].map fun n => toString (fixture n)
  IO.FS.writeFile "ordered.expected" (String.intercalate " " ordered ++ "\n")

#print axioms normalized
#print axioms sameBudget
#print axioms retryDeadline
-- Bindings are ordered from the innermost scope outward. A collected
-- import reserves a name. The signature table independently decides
-- whether this name has a visible receiver of the required type.
structure Binding where
  name : Nat
  namedImport : Bool
  depth : Nat
  mutableSlot : Bool

def permits (n : Nat) : List Binding → Bool
  | [] => true
  | b :: bs => if b.name == n then b.namedImport && b.depth == 0 && !b.mutableSlot
               else permits n bs

def resolves (n : Nat) (eligible : Bool) (bs : List Binding) : Bool :=
  eligible && permits n bs

theorem imported (n : Nat) (eligible : Bool) :
    resolves n eligible [⟨n,true,0,false⟩] = eligible := by
  simp [resolves, permits]

theorem shadowed (n depth : Nat) (mutableSlot eligible : Bool) (bs : List Binding) :
    resolves n eligible (⟨n,false,depth,mutableSlot⟩ :: bs) = false := by
  simp [resolves, permits]

theorem reserved_only (n : Nat) (bs : List Binding) :
    resolves n false bs = false := by rfl

theorem skip_other (n : Nat) (eligible : Bool) (bs : List Binding) (b : Binding)
    (other : b.name ≠ n) :
    resolves n eligible (b :: bs) = resolves n eligible bs := by
  simp [resolves, permits, other]

#print axioms imported
#print axioms shadowed
#print axioms reserved_only
#print axioms skip_other

end LiveCancellation
