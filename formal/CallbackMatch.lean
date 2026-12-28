namespace CallbackMatch

-- Counts for one outer name. A refuted pattern has no guard reads.
-- When a guard fails, only the guard has run.
structure Arm where
  guardReads : Nat
  bodyReads : Nat

inductive Runs : List Arm → Nat → Prop where
  | select (a : Arm) (tail : List Arm) : Runs (a :: tail) (a.guardReads + a.bodyReads)
  | miss (a : Arm) {tail : List Arm} {n : Nat} :
      Runs tail n → Runs (a :: tail) n
  | retry (a : Arm) {tail : List Arm} {n : Nat} :
      Runs tail n → Runs (a :: tail) (a.guardReads + n)

def uniform (arms : List Arm) (common : Nat) : Prop :=
  ∀ a ∈ arms, a.guardReads = 0 ∧ a.bodyReads = common

theorem paths {arms : List Arm} {n common : Nat} (run : Runs arms n)
    (cert : uniform arms common) : n = common := by
  induction run with
  | select a tail =>
    obtain ⟨g,b⟩ := cert a (by simp)
    simp [g,b]
  | miss a run ih =>
    apply ih
    exact fun b mem => cert b (List.mem_cons_of_mem _ mem)
  | retry a run ih =>
    rw [(cert a (by simp)).1, Nat.zero_add]
    apply ih
    exact fun b mem => cert b (List.mem_cons_of_mem _ mem)

theorem callOnce {arms : List Arm} {n subject common : Nat}
    (run : Runs arms n) (cert : uniform arms common)
    (once : subject + common = 1) : subject + n = 1 := by
  rw [paths run cert, once]

theorem required {arms : List Arm} {common : Nat} (cert : uniform arms common)
    (a : Arm) (member : a ∈ arms) : a.bodyReads = common :=
  (cert a member).2

theorem guardWouldRepeat (a : Arm) (extra : a.guardReads > 0)
    {tail : List Arm} (run : Runs tail 1) :
    ∃ n, Runs (a :: tail) n ∧ n > 1 :=
  ⟨_, .retry a run, by omega⟩

theorem localAccounting (body guard width outer : Nat)
    (fresh : body + guard = outer + width) :
    body + guard - width = outer := by omega

-- If all guard paths preserve the outer name, the common count is
-- also necessary for the abstract model that admits every arm.
theorem allSelections {arms : List Arm} {a : Arm}
    (mem : a ∈ arms) : Runs arms (a.guardReads + a.bodyReads) := by
  induction arms with
  | nil => simp at mem
  | cons head tail ih =>
    rcases List.mem_cons.mp mem with eq | rest
    · subst head
      exact .select _ _
    · exact .miss _ (ih rest)

theorem characterization {arms : List Arm} {common : Nat}
    (guards : ∀ a ∈ arms, a.guardReads = 0) :
    uniform arms common ↔ ∀ n, Runs arms n → n = common := by
  constructor
  · exact fun cert _ run => paths run cert
  · intro every a mem
    have g := guards a mem
    have h := every _ (allSelections mem)
    rw [g, Nat.zero_add] at h
    exact ⟨g,h⟩

def rows : IO Unit := do
  for a in [0,1,2] do
    for b in [0,1,2] do
      for x in [3,4] do
        let valid := a == 1 && b == 1
        IO.println s!"{a} {b} {x} {valid} {if x == 3 then 128 else 116}"

#print axioms allSelections
#print axioms characterization
#print axioms paths
#print axioms callOnce
#print axioms required
#print axioms guardWouldRepeat
#print axioms localAccounting
end CallbackMatch
