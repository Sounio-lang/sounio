import RuntimeStudy

namespace BoundObservations
open RuntimeStudy BuiltinRecord SignedRecord

-- The compiled header fixes the size of the local program before the
-- observed words. The two final claim words are checked by deliver.
theorem splitPrefix (p q xs ys : List Nat) (h : p.length = q.length) :
    p ++ xs = q ++ ys ↔ p = q ∧ xs = ys := by
  constructor
  · intro eq
    have same := congrArg (List.take p.length) eq
    have hp : p = q := by
      rw [List.take_left, h, List.take_left] at same
      exact same
    subst q
    exact ⟨rfl,List.append_cancel_left eq⟩
  · rintro ⟨rfl,rfl⟩
    rfl

theorem bound (id : Int) (issued : Nat) (p q expected actual : List Nat)
    (computed : Option Int) (s m : Nat) (y : Int) (width : q.length = p.length) :
    deliver id (p ++ expected) (header false issued (q ++ actual)) computed s m = some y ↔
    (0 < id ∧ id ≤ maxWord) ∧ (issued : Int) = id ∧
    (q = p ∧ actual = expected) ∧ computed = some y ∧ encode y = (s,m) ∧ y.natAbs ≤ maxWord := by
  rw [exact_delivery, splitPrefix q p actual expected width]

theorem sameResultInsufficient (id : Int) (p expected actual : List Nat)
    (y : Int) (different : actual ≠ expected) :
    deliver id (p ++ expected) (header false id.toNat (p ++ actual))
      (some y) (encode y).1 (encode y).2 = none := by
  cases h : deliver id (p ++ expected) (header false id.toNat (p ++ actual))
      (some y) (encode y).1 (encode y).2 with
  | none => rfl
  | some v => exact (different (List.append_cancel_left ((exact_delivery ..).mp h).2.2.1)).elim

#print axioms splitPrefix
#print axioms bound
#print axioms sameResultInsufficient
end BoundObservations
