import Init

namespace ParallelEvidence

-- Slots identify lexical acquisitions, independent of study labels. Two
-- observations of one study may own distinct slots.
abbrev Live := List Nat

def takePair (s : Live) (a b : Nat) : Option Live :=
  if a ∈ s ∧ b ∈ s ∧ a ≠ b then some ((s.erase a).erase b) else none

theorem disjoint_iff (s : Live) (a b : Nat) :
    (takePair s a b).isSome ↔ a ∈ s ∧ b ∈ s ∧ a ≠ b := by
  unfold takePair
  split <;> simp_all

theorem overlap_rejected (s : Live) (a : Nat) : takePair s a a = none := by
  simp [takePair]

theorem order_independent (s : Live) (a b : Nat) :
    takePair s a b = takePair s b a := by
  unfold takePair
  rw [List.erase_comm a b]
  split <;> split <;> grind

variable {s t : Live} {a b : Nat}

theorem pair_sound (h : takePair s a b = some t) :
    a ∈ s ∧ b ∈ s ∧ a ≠ b ∧ t = (s.erase a).erase b := by
  unfold takePair at h
  split at h <;> grind

theorem preserves_others (h : takePair s a b = some t) (x : Nat)
    (ha : x ≠ a) (hb : x ≠ b) : x ∈ t ↔ x ∈ s := by
  rw [(pair_sound h).2.2.2, List.mem_erase_of_ne hb, List.mem_erase_of_ne ha]

theorem no_replay (h : takePair s a b = some t) (fresh : s.Nodup) :
    a ∉ t ∧ b ∉ t := by
  rw [(pair_sound h).2.2.2, List.mem_erase_of_ne (pair_sound h).2.2.1]
  exact ⟨fresh.not_mem_erase, (fresh.erase a).not_mem_erase⟩

theorem exactly_two (h : takePair s a b = some t) : t.length + 2 = s.length := by
  obtain ⟨ha,hb,hab,rfl⟩ := pair_sound h
  have h' := (List.mem_erase_of_ne hab.symm).mpr hb
  have p := List.length_pos_of_mem h'
  rw [List.length_erase_of_mem h', List.length_erase_of_mem ha]
  rw [List.length_erase_of_mem ha] at p
  omega

theorem fresh_pair (s : Live) (a b : Nat) (h : a ≠ b) :
    takePair (b :: a :: s) a b = some s := by
  rw [order_independent]
  simp [takePair,h.symm]

-- The head of each iteration has a fixed lexical owner set. Loop-local
-- slots must be gone on every back edge. A function return owes nothing.
inductive Edge where
  | back | next | leave | finish
  deriving DecidableEq

def accepts (entry current : Live) : Edge → Bool
  | .finish => current == []
  | _ => current == entry

theorem back_exact (e l : Live) : accepts e l .back ↔ l = e := by simp [accepts]
theorem continue_exact (e l : Live) : accepts e l .next ↔ l = e := by simp [accepts]
theorem break_exact (e l : Live) : accepts e l .leave ↔ l = e := by simp [accepts]
theorem return_exact (e l : Live) : accepts e l .finish ↔ l = [] := by simp [accepts]

inductive Run : Live → Nat → Live → Prop where
  | zero {entry} : Run entry 0 entry
  | stop {entry} (l) (h : accepts entry l .leave) : Run entry 1 l
  | step {entry} (l n out) (edge : Edge) (h : edge = .back ∨ edge = .next)
      (accepted : accepts entry l edge) (tail : Run l n out) : Run entry (n+1) out

theorem loop_preserves (entry out : Live) (n : Nat) (ok : Run entry n out) :
    out = entry := by
  induction ok with
  | zero => rfl
  | stop l h => exact (break_exact _ _).mp h
  | step l n out edge h accepted _ ih =>
    rw [ih]
    rcases h with rfl | rfl <;> simpa [accepts] using accepted

-- Separate a function return from an empty live set at a loop exit.
-- None has no successor. Some [] has a reachable successor with no owners.
def successor (edge : Edge) (current : Live) : Option Live :=
  if edge == .finish then none else some current

theorem successor_exact (entry current : Live) (edge : Edge)
    (ok : accepts entry current edge) :
    (successor edge current = none ∧ current = []) ∨
    successor edge current = some entry := by
  cases edge <;> simp_all [accepts, successor]

-- Joining the false guard with an accepted terminating body must never
-- replace the zero-iteration state with the consumed return environment.
theorem zero_trip_join (entry current : Live) (edge : Edge)
    (ok : accepts entry current edge) :
    (successor edge current).getD entry = entry := by
  rcases successor_exact entry current edge ok with ⟨h, _⟩ | h <;> simp [h]

theorem no_local_leak (entry out : Live) (n x : Nat)
    (ok : Run entry n out) (fresh : x ∉ entry) : x ∉ out := by
  rwa [loop_preserves entry out n ok]

theorem pair_restores (entry : Live) (i j : Nat) (h : i ≠ j)
    (out : Live) (ok : takePair (j :: i :: entry) i j = some out) :
    accepts entry out .back ∧ accepts entry out .next ∧ accepts entry out .leave := by
  rw [fresh_pair entry i j h] at ok
  simp [accepts, Option.some.inj ok]

-- Compare all subsets of {outer a, outer b, local c, local d} at
-- each of four control edges. The shell only renders source syntax.
def matrix : IO Unit := do
  for mask in [:16] do
    let pending := [3,2,1,0].filter fun i => !mask.testBit i
    for (name,edge) in [("back", Edge.back), ("next", .next), ("leave", .leave), ("finish", .finish)] do
      let verdict := if accepts [1,0] pending edge then "accept" else "reject"
      IO.println s!"{mask} {name} {verdict}"

-- Independent specification of the two fixed acquisition contracts.
def charge (n i : Int) : Int :=
  if n+i > 5 then (if n > 4 then -3 else -1)
  else if n > 4 then -2 else 2*(n+i)+3*n

theorem admitted_budget (n i : Int) (_hn : n ≥ 0) (_hi : i ≥ 0)
    (valid : charge n i ≥ 0) : charge n i ≤ 22 := by
  unfold charge at *
  split <;> split <;> grind

theorem reject_both (n i : Int) (ha : n+i > 5) (hb : n > 4) :
    charge n i = -3 := by simp [charge,ha,hb]

-- A completed side has a fixed position, regardless of completion order.
-- Missing worker results are distinct from signed application rejections.
inductive Side where
  | left (word : Int)
  | right (word : Int)

def collect (combine : Int → Int → Int) : List Side → Option Int
  | [.left x, .right y] | [.right y, .left x] => some (combine x y)
  | _ => none

theorem completion_order (f : Int → Int → Int) (x y : Int) :
    collect f [.left x,.right y] = collect f [.right y,.left x] := rfl

theorem incomplete (f : Int → Int → Int) (v : Side) :
    collect f [v] = none := by cases v <;> rfl

theorem duplicate_side (f : Int → Int → Int) (x y : Int) :
    collect f [.left x,.left y] = none ∧ collect f [.right x,.right y] = none :=
  ⟨rfl,rfl⟩

theorem ordered_arguments (x y : Int) :
    collect (fun a b => 100*a+b) [.right y,.left x] = some (100*x+y) := rfl

theorem charge_exact (n i : Int) (hn : 0 ≤ n) (hi : 0 ≤ i) :
    0 ≤ charge n i ↔ n+i ≤ 5 ∧ n ≤ 4 := by
  unfold charge
  split <;> split <;> omega

def verify (path : String) : IO Unit := do
  let mut expected := ""
  for n in ([0,1,2,3,4,5,6,9999,10000,10001] : List Int) do
    for i in ([1,3,4,5] : List Int) do
      expected := expected ++ s!"{charge n i} "
    expected := expected ++ "2\n"
  if (← IO.FS.readFile path) != expected then throw (IO.userError "wrong charge, loop schedule or reference")
  IO.println "Lean verified 40 native pairs and 10 surviving references"

end ParallelEvidence

#print axioms ParallelEvidence.disjoint_iff
#print axioms ParallelEvidence.overlap_rejected
#print axioms ParallelEvidence.order_independent
#print axioms ParallelEvidence.pair_sound
#print axioms ParallelEvidence.preserves_others
#print axioms ParallelEvidence.no_replay
#print axioms ParallelEvidence.exactly_two
#print axioms ParallelEvidence.fresh_pair
#print axioms ParallelEvidence.back_exact
#print axioms ParallelEvidence.continue_exact
#print axioms ParallelEvidence.break_exact
#print axioms ParallelEvidence.return_exact
#print axioms ParallelEvidence.loop_preserves
#print axioms ParallelEvidence.no_local_leak
#print axioms ParallelEvidence.pair_restores
#print axioms ParallelEvidence.admitted_budget
#print axioms ParallelEvidence.reject_both
#print axioms ParallelEvidence.completion_order
#print axioms ParallelEvidence.incomplete
#print axioms ParallelEvidence.duplicate_side
#print axioms ParallelEvidence.ordered_arguments
#print axioms ParallelEvidence.charge_exact

#print axioms ParallelEvidence.successor_exact
#print axioms ParallelEvidence.zero_trip_join
