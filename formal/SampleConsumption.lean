import SampleWindow

namespace SampleConsumption
open SampleWindow BuiltinRecord SignedRecord

-- One stable receipt name. Order attempts by their atomic no-replace link.
-- A failed directory sync after linking still leaves the name occupied.
structure Attempt where
  verified : Option Int
  prepared : Bool
  confirmed : Bool

def step (used : Bool) (a : Attempt) : Bool × Option Int :=
  match a.verified with
  | none => (used, none)
  | some y =>
    if used || !a.prepared then (used, none)
    else (true, if a.confirmed then some y else none)

def deliveries : Bool → List Attempt → List Int
  | _, [] => []
  | used, a :: rest =>
    let (next, result) := step used a
    result.toList ++ deliveries next rest

theorem spent (xs : List Attempt) : deliveries true xs = [] := by
  induction xs with
  | nil => rfl
  | cons a rest ih =>
    cases h : a.verified <;> simp [deliveries, step, h, ih]

theorem atMostOnce (xs : List Attempt) : (deliveries false xs).length ≤ 1 := by
  induction xs with
  | nil => simp [deliveries]
  | cons a rest ih =>
    rcases a with ⟨v,p,c⟩
    cases v <;> cases p <;> cases c <;> simp [deliveries, step, spent, ih]

theorem unconfirmed (y : Int) (xs : List Attempt) :
    deliveries false (⟨some y,true,false⟩ :: xs) = [] := by
  simp [deliveries, step, spent]

theorem accepts (used p c : Bool) (v : Option Int) (y : Int) :
    (step used ⟨v,p,c⟩).2 = some y ↔
      used = false ∧ v = some y ∧ p = true ∧ c = true := by
  cases used <;> cases v <;> cases p <;> cases c <;> simp [step]

theorem rejected (used p c : Bool) (xs : List Attempt) :
    deliveries used (⟨none,p,c⟩ :: xs) = deliveries used xs := by
  simp [deliveries, step]

theorem verifiedDelivery (id : Nat) (model : List Nat) (device seq tick : Nat)
    (xs actual : List Nat) (now age : Int) (computed : Option Int) (s m : Nat)
    (used p c : Bool) (y : Int) :
    (step used ⟨readAt id model device seq tick xs actual now age computed s m,p,c⟩).2 = some y ↔
    used = false ∧ ((id > 0 ∧ device > 0 ∧ seq > 0 ∧ valid tick now age) ∧
      actual = samplePrefix id model device seq tick xs ∧ computed = some y ∧
      encode y = (s,m) ∧ y.natAbs ≤ maxWord) ∧
      p = true ∧ c = true := by
  rw [accepts, delivery]

#print axioms verifiedDelivery
#print axioms spent
#print axioms atMostOnce
#print axioms unconfirmed
#print axioms accepts
#print axioms rejected
end SampleConsumption
