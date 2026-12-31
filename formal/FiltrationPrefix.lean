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

namespace FiltrationPrefix

-- One outstanding owner moves through three phases. The lexical checker
-- can act only on the local list. The inherited list is inaccessible.
inductive Phase where
  | ready (prefixId : Nat)
  | sealed (prefixId stakeId : Nat)
  deriving DecidableEq

-- The counter follows the checker updates at open (+1), reveal and
-- advance (unchanged), and close (-1), even below other live owners.
inductive LocalStep : List Phase → Int → List Phase → Prop where
  | acquire (p : Nat) (xs : List Phase) : LocalStep xs 1 (.ready p :: xs)
  | reveal (p b : Nat) (xs : List Phase) :
      LocalStep (.ready p :: xs) 0 (.sealed p b :: xs)
  | advance (p b q : Nat) (xs : List Phase) :
      LocalStep (.sealed p b :: xs) 0 (.ready q :: xs)
  | close (p : Nat) (xs : List Phase) : LocalStep (.ready p :: xs) (-1) xs
  | under (x : Phase) {xs ys d} : LocalStep xs d ys → LocalStep (x :: xs) d (x :: ys)

theorem local_accounting {a b : List Phase} {d : Int} (h : LocalStep a d b) :
    (a.length : Int) + d = b.length := by
  induction h <;> simp_all <;> omega

inductive Trace : List Phase → Int → List Phase → Prop where
  | empty (xs) : Trace xs 0 xs
  | step {xs ys zs d e} : Trace xs d ys → LocalStep ys e zs → Trace xs (d + e) zs

theorem trace_accounting {a b : List Phase} {d : Int} (h : Trace a d b) :
    (a.length : Int) + d = b.length := by
  induction h with
  | empty => simp
  | step _ edge ih =>
    have := local_accounting edge
    omega

theorem balanced_trace {inner : List Phase} (outer : List Phase)
    (h : Trace [] 0 inner) : inner ++ outer = outer := by
  have zero : inner.length = 0 := by
    have eq := trace_accounting h
    simp only [List.length_nil] at eq
    omega
  simp [List.length_eq_zero_iff.mp zero]

-- The numeric back-edge check recovers the full inherited identities
-- precisely because lookup cannot reach the outer suffix.
theorem frame_exact (inner outer : List Phase) :
    (inner ++ outer).length = outer.length ↔ inner ++ outer = outer := by
  constructor
  · intro h
    have empty : inner = [] := by simpa using h
    simp [empty]
  · intro h
    rw [h]

theorem no_pending_seal (p b : Nat) (inner outer : List Phase) :
    ((Phase.sealed p b :: inner) ++ outer).length ≠ outer.length := by
  simp only [List.length_append, List.length_cons]
  omega

theorem nested_exit (inner middle outer : List Phase)
    (ok : (inner ++ (middle ++ outer)).length = (middle ++ outer).length) :
    (inner ++ (middle ++ outer)).length = outer.length ↔ middle = [] := by
  rw [ok]
  simp

theorem callable_return (inner outer : List Phase) (ok : inner.length = 0) :
    inner ++ outer = outer := by
  simp [List.length_eq_zero_iff.mp ok]

end FiltrationPrefix

#print axioms FiltrationPrefix.local_accounting
#print axioms FiltrationPrefix.frame_exact
#print axioms FiltrationPrefix.no_pending_seal
#print axioms FiltrationPrefix.nested_exit
#print axioms FiltrationPrefix.callable_return
#print axioms FiltrationPrefix.trace_accounting
#print axioms FiltrationPrefix.balanced_trace

namespace FiltrationPrefix

-- The specification compares identities. The implementation sees only
-- the live count and the count inherited from the nearest loop.
inductive Exit where
  | leaveLoop
  | nextIteration
  | leaveFunction

def expectedExit (edge : Exit) (inner outer : List Phase) : Bool :=
  match edge with
  | .leaveFunction => decide (inner ++ outer = [])
  | .leaveLoop | .nextIteration => decide (inner ++ outer = outer)

def countExit (edge : Exit) (live inherited : Nat) : Bool :=
  match edge with
  | .leaveFunction => live == 0
  | .leaveLoop | .nextIteration => live == inherited

theorem exit_correspondence (edge : Exit) (inner outer : List Phase) :
    countExit edge (inner ++ outer).length outer.length =
      expectedExit edge inner outer := by
  cases edge <;> apply Bool.eq_iff_iff.mpr <;>
    simp only [countExit, expectedExit, beq_iff_eq, decide_eq_true_eq]
  · exact frame_exact inner outer
  · exact frame_exact inner outer
  · exact List.length_eq_zero_iff

theorem exit_after_trace {inner : List Phase} {d : Int}
    (edge : Exit) (outer : List Phase) (h : Trace [] d inner) :
    countExit edge (outer.length + d.toNat) outer.length =
      expectedExit edge inner outer := by
  have eq := trace_accounting h
  simp only [List.length_nil] at eq
  have size : outer.length + d.toNat = (inner ++ outer).length := by
    rw [List.length_append]
    omega
  rw [size, exit_correspondence]

-- The fixture opens disjoint groups of outer and local handles. The
-- source generator emits closes after the tested edge to isolate the
-- early-exit diagnostic from the ordinary end-of-block check.
def exitRows : IO Unit := do
  for (name,edge) in [("break", Exit.leaveLoop), ("continue", Exit.nextIteration),
                       ("return", Exit.leaveFunction)] do
    for inherited in [:3] do
      for live in [:3] do
        let outer := (List.range inherited).map Phase.ready
        let inner := (List.range live).map fun i => Phase.ready (inherited+i)
        IO.println s!"{name} {inherited} {live} {expectedExit edge inner outer}"

end FiltrationPrefix

#print axioms FiltrationPrefix.exit_correspondence
#print axioms FiltrationPrefix.exit_after_trace
