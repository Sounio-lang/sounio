import AcquisitionIdentity

namespace AcquisitionDirectory
open AcquisitionIdentity SampleConsumption

-- Directory IDs stand for open directory objects, independent of names.
-- A missing entry also represents a descriptor for a non-directory.
abbrev Table := Nat → Option Nat

def parent (cwd : Nat) (dirs : Table) (fd : Option Int) : Option Nat :=
  match fd with
  | none => some cwd
  | some n => if 0 ≤ n ∧ n ≤ 2147483647 then dirs n.toNat else none

theorem explicit (cwd : Nat) (dirs : Table) (fd : Int) (dir : Nat) :
    parent cwd dirs (some fd) = some dir ↔
    0 ≤ fd ∧ fd ≤ 2147483647 ∧ dirs fd.toNat = some dir := by
  simp [parent, and_assoc]

theorem noFallback (cwd : Nat) (dirs : Table) (fd : Int)
    (bad : fd < 0 ∨ 2147483647 < fd ∨ dirs fd.toNat = none) :
    parent cwd dirs (some fd) = none := by
  simp only [parent]
  split
  · rcases bad with h|h|h
    · omega
    · omega
    · exact h
  · rfl

theorem noTruncation (fd : Int) (lo : 0 ≤ fd) (hi : fd ≤ 2147483647) :
    fd % 4294967296 = fd := by omega

structure Request where
  cwd : Nat
  dirs : Table
  fd : Option Int
  event : Event

def selectDir (dir : Nat) (r : Request) : Option Event :=
  if parent r.cwd r.dirs r.fd = some dir then some r.event else none

def trace (dir d s : Nat) (rs : List Request) :=
  competing d s (rs.filterMap (selectDir dir))

theorem isolated (dir d s : Nat) (r : Request) (rs : List Request)
    (other : parent r.cwd r.dirs r.fd ≠ some dir) :
    trace dir d s (r :: rs) = trace dir d s rs := by
  simp [trace, selectDir, other]

theorem alias (dir d s : Nat) (a b : Request) (rs : List Request)
    (same : a.event = b.event)
    (ha : parent a.cwd a.dirs a.fd = some dir)
    (hb : parent b.cwd b.dirs b.fd = some dir) :
    trace dir d s (a :: rs) = trace dir d s (b :: rs) := by
  simp [trace, selectDir, ha, hb, same]

theorem onePerDirectory (dir d s : Nat) (rs : List Request) :
    (deliveries false (trace dir d s rs)).length ≤ 1 :=
  oneDelivery d s _

#print axioms explicit
#print axioms noFallback
#print axioms noTruncation
#print axioms isolated
#print axioms alias
#print axioms onePerDirectory

-- Model a worker with one open receipt directory at fd 9.
def rows : IO Unit := do
  for fd in ([-100,-1,0,8,10,2147483647,2147483648,4294967305,9223372036854775807,9] : List Int) do
    let target := parent 1 (fun n => if n == 9 then some 2 else none) (some fd)
    IO.println s!"{fd} {if target == some 2 then 150 else -1}"

end AcquisitionDirectory
