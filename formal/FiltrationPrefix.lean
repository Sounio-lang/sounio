import PredictableEvidence

namespace FiltrationPrefix
open PredictableEvidence

-- A reveal records binding identities as well as its payload. Equal stakes
-- chosen from distinct bindings do not authorize the same transition.
structure Seal where
  prefixId : Nat
  stakeId : Nat
  bit : Bool
  used : Bool

def consume (p b : Nat) (s : Seal) : Option Seal :=
  if s.prefixId = p ∧ s.stakeId = b ∧ s.used = false
  then some { s with used := true } else none

theorem exact_pair {p b : Nat} {s t : Seal} (ok : consume p b s = some t) :
    s.prefixId = p ∧ s.stakeId = b ∧ s.used = false ∧ t.bit = s.bit ∧ t.used = true := by
  unfold consume at ok
  split at ok
  · rename_i h
    cases ok
    exact ⟨h.1,h.2.1,h.2.2,rfl,rfl⟩
  · contradiction

theorem replay_rejected {p b : Nat} {s t : Seal} (ok : consume p b s = some t)
    (q c : Nat) : consume q c t = none := by
  simp [consume, (exact_pair ok).2.2.2.2]

def choose (h : History) : Stake h :=
  match h.bits.getLast? with
  | none => ⟨500, by decide⟩
  | some false => ⟨250, by decide⟩
  | some true => ⟨750, by decide⟩

theorem second_stake (x y : Bool) :
    (choose (atTime 123456 1 [x,y])).bet = if x then 750 else 250 := by
  cases x <;> rfl

def rows : IO Unit := do
  for x in [false,true] do
    for y in [false,true] do
      let h := atTime 123456 1 [x,y]
      let b := choose h
      let next := advance h b ⟨y⟩
      IO.println s!"0 {next.bits.length} {next.bits.count true} {x.toNat} {b.bet} {y.toNat}"

end FiltrationPrefix

#print axioms FiltrationPrefix.exact_pair
#print axioms FiltrationPrefix.replay_rejected
#print axioms FiltrationPrefix.second_stake

namespace FiltrationPrefix

-- A declaration is visible at an extension of its exact history. Equal
-- lengths alone never suffice to exchange two unrelated prefixes.
def available (a b : PredictableEvidence.History) : Prop :=
  a.origin = b.origin ∧ ∃ tail, b.bits = a.bits ++ tail

theorem transport {a b c : PredictableEvidence.History}
    (ab : available a b) (bc : available b c) : available a c := by
  obtain ⟨hab,u,hu⟩ := ab
  obtain ⟨hbc,v,hv⟩ := bc
  exact ⟨hab.trans hbc,u ++ v,by rw [hv,hu,List.append_assoc]⟩

theorem no_future {a b : PredictableEvidence.History}
    (later : b.bits.length < a.bits.length) : ¬ available a b := by
  rintro ⟨_,tail,h⟩
  rw [h,List.length_append] at later
  omega

-- history_outer accumulates both orders. This is precisely the mixed
-- difference of a product of two linear forms, including on the diagonal.
theorem outer_difference (k a b ai aj bi bj : Int) :
    k*(a+ai+aj)*(b+bi+bj) - k*(a+ai)*(b+bi) -
    k*(a+aj)*(b+bj) + k*a*b = k*ai*bj + k*aj*bi := by
  grind

theorem lineage_cancellation (x y z : Int) :
    x*x + y*y - y*x - y*y + z*z = x*x - x*y + z*z := by
  grind

end FiltrationPrefix

#print axioms FiltrationPrefix.transport
#print axioms FiltrationPrefix.no_future
#print axioms FiltrationPrefix.outer_difference
#print axioms FiltrationPrefix.lineage_cancellation
