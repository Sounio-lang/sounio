import BuiltinRecord

namespace SampleWindow
open BuiltinRecord SignedRecord

-- Ticks use a common caller-supplied scale and epoch. The reference
-- and budget are local policy, never decoded from the sample.
def valid (captured now age : Int) : Prop :=
  0 ≤ captured ∧ captured ≤ now ∧ now ≤ maxWord ∧ now - captured ≤ age ∧ age ≤ maxWord

instance (c n a : Int) : Decidable (valid c n a) := by unfold valid; infer_instance

theorem noOverflow (c n : Int) (hc : 0 ≤ c) (hn : c ≤ n) (hm : n ≤ maxWord) :
    0 ≤ n - c ∧ n - c ≤ maxWord := by omega

theorem deadline (c n a : Int) :
    valid c n a ↔ 0 ≤ c ∧ c ≤ n ∧ n ≤ maxWord ∧ n ≤ c + a ∧ a ≤ maxWord := by
  unfold valid
  omega

theorem expiry (c n a later : Int) (expired : a < n - c) (hl : n ≤ later) :
    ¬valid c later a := by unfold valid; omega

def samplePrefix (id : Nat) (model : List Nat) (device seq tick : Nat) (xs : List Nat) :=
  [83697879,6,id] ++ model ++ [device,seq,tick] ++ xs

def readAt (id : Nat) (model : List Nat) (device seq tick : Nat) (xs actual : List Nat)
    (now age : Int) (computed : Option Int) (s m : Nat) :=
  if id > 0 ∧ device > 0 ∧ seq > 0 ∧ valid tick now age then
    accept (samplePrefix id model device seq tick xs) actual computed s m
  else none

theorem delivery (id : Nat) (model : List Nat) (device seq tick : Nat) (xs actual : List Nat)
    (now age : Int) (computed : Option Int) (s m : Nat) (y : Int) :
    readAt id model device seq tick xs actual now age computed s m = some y ↔
    (id > 0 ∧ device > 0 ∧ seq > 0 ∧ valid tick now age) ∧
    actual = samplePrefix id model device seq tick xs ∧ computed = some y ∧
    encode y = (s,m) ∧ y.natAbs ≤ maxWord := by
  unfold readAt
  split <;> simp_all [exactClaim]

theorem stamp (id : Nat) (model : List Nat) (d e i j t u : Nat) (xs ys : List Nat) :
    samplePrefix id model d i t xs = samplePrefix id model e j u ys ↔
    d = e ∧ i = j ∧ t = u ∧ xs = ys := by
  simp [samplePrefix, List.append_assoc]

theorem otherVersion (id : Nat) (model : List Nat) (d i t v : Nat) (xs ys : List Nat)
    (different : v ≠ 6) : samplePrefix id model d i t xs ≠ 83697879 :: v :: ys := by
  simp [samplePrefix, Ne.symm different]

#print axioms noOverflow
#print axioms deadline
#print axioms expiry
#print axioms delivery
#print axioms stamp
#print axioms otherVersion

-- Independent byte oracle for family 43 at the largest study ID.
def policyBytes : String :=
  let model := (policy false 10000).drop 3
  EvidenceRecord.wire (samplePrefix maxWord model 17 23 100 [12,3] ++ [0,4])

def rows : IO Unit := do
  for tick in ([0,100,9223372036854775806,9223372036854775807] : List Int) do
    for now in ([-1,0,99,100,110,111,9223372036854775806,9223372036854775807] : List Int) do
      for age in ([-1,0,1,10,9223372036854775807] : List Int) do
        IO.println s!"{tick} {now} {age} {if valid tick now age then 150 else -1}"
end SampleWindow
