import PublicationEvent

namespace ClockHistory
open EvidenceClock

-- Index 0 holds ordinal 1. Only successful reads extend the local log.
def append (log : List Nat) (next : State) : List Nat :=
  if next.status = 0 then log ++ [next.tick] else log

def recorded (log : List Nat) (issued tick : Nat) : Prop :=
  0 < issued ∧ log[issued - 1]? = some tick

def replay (log : List Nat) (live reference origin : State) (issued : Nat) (age : Int) :=
  PublicationEvent.replay live reference origin issued age ∧
  recorded log issued origin.tick

theorem exactAppend (log : List Nat) (s : State) (size : log.length = s.ordinal)
    (error i t : Nat) (next : State) (step : next = advance s error i t) :
    (append log next).length = next.ordinal ∧
    (next.status = 0 → recorded (append log next) next.ordinal next.tick) := by
  subst next
  by_cases ok : (advance s error i t).status = 0
  · obtain ⟨hs,he,hi,ht⟩ := (successful s error i t).mp ok
    simp [append,advance,hs,he,hi,Nat.not_lt.mpr ht,recorded,← size]
  · simp [append,ok]
    unfold advance
    split <;> simp_all
    split <;> simp_all
    split <;> simp_all
    split <;> simp_all [advance]

theorem preserved (log : List Nat) (next : State) (i t : Nat) (h : recorded log i t) :
    recorded (append log next) i t := by
  have lt := (List.getElem?_eq_some_iff.mp h.2).choose
  refine ⟨h.1, ?_⟩
  unfold append
  split
  · rw [List.getElem?_append_left lt]
    exact h.2
  · exact h.2

theorem noSubstitution (log : List Nat) (live reference origin : State)
    (issued observed : Nat) (age : Int) (actual : recorded log issued observed)
    (ok : replay log live reference origin issued age) : origin.tick = observed := by
  exact Option.some.inj (ok.2.2.symm.trans actual.2)

theorem indexBound (live reference origin : State) (issued : Nat) (age : Int)
    (ok : PublicationEvent.replay live reference origin issued age) :
    issued - 1 < live.ordinal := by
  have := ok.2
  omega

theorem growBound (cap : Nat) (fits : cap ≤ 576460752303423487) :
    (cap + cap) * 8 ≤ 9223372036854775807 := by omega

#print axioms exactAppend
#print axioms preserved
#print axioms noSubstitution
#print axioms indexBound
#print axioms growBound
end ClockHistory
