import BuiltinRecord

namespace SourceRecord
open EvidenceRecord BuiltinRecord SignedRecord

-- V4 specification for loss(missing, scheduled). Inputs occupy registers
-- 10 and 11. Destinations start at 12, in instruction order.
def guard (op a b : Nat) := [op,a,b,1]
def literal (n : Nat) := [0,n,4,0]
def bounds (r : Nat) := [11,r,4,2, 9,r,9,2]

def rateBody (scale : Nat) : List Nat :=
  [10000,2,21,11,4] ++ "loss".toList.map Char.toNat ++
  bounds 10 ++ bounds 11 ++ literal 0 ++ guard 10 11 16 ++ guard 9 10 11 ++
  literal scale ++ [3,10,19,0, 4,20,11,0] ++ guard 11 21 4

theorem scale_injective (a b : Nat) (h : rateBody a = rateBody b) : a = b := by
  have same := congrArg (fun words => words[38]?) h
  change some a = some b at same
  exact Option.some.inj same

theorem different_program (id a b : Nat) (different : a ≠ b)
    (computed : Option Int) (s m : Nat) :
    accept (header false id (rateBody a)) (header false id (rateBody b)) computed s m = none := by
  have unequal : header false id (rateBody b) ≠ header false id (rateBody a) := by
    intro eq
    simp [header] at eq
    exact different (scale_injective b a eq).symm
  simp [accept, unequal]

theorem equal_value_distinct_contract :
    3 * 1000 / 20 = 3 * 1001 / 20 ∧ rateBody 1000 ≠ rateBody 1001 :=
  ⟨by decide, fun h => (by decide : (1000 : Nat) ≠ 1001) (scale_injective _ _ h)⟩

#print axioms scale_injective
#print axioms different_program
#print axioms equal_value_distinct_contract

def fixture : String :=
  wire (header false maxWord (rateBody 1000) ++ [3,20,0,3*1000/20])

end SourceRecord
