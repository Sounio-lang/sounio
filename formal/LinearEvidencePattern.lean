namespace LinearEvidencePattern
def move (live : List Nat) (k : Nat) : Option (List Nat) :=
  if k ∈ live then some (live.erase k) else none

theorem consumed_once {live : List Nat} (unique : live.Nodup) (k : Nat) :
    (move live k).bind (fun rest => move rest k) = none := by
  by_cases h : k ∈ live <;> simp [move,h,unique.not_mem_erase]

theorem siblings {live : List Nat} {x y : Nat} (ne : y ≠ x)
    (hx : x ∈ live) (hy : y ∈ live) :
    (move live x).bind (fun rest => move rest y) =
      some ((live.erase x).erase y) := by
  have h := (List.mem_erase_of_ne ne).mpr hy
  simp [move,hx,h]

theorem branch_order {live : List Nat} {x y : Nat} (ne : y ≠ x)
    (hx : x ∈ live) (hy : y ∈ live) :
    (move live x).bind (fun rest => move rest y) =
    (move live y).bind (fun rest => move rest x) := by
  rw [siblings ne hx hy, siblings ne.symm hy hx, List.erase_comm]

theorem no_partial_move {live : List Nat} {k : Nat} (h : k ∈ live) :
    move live k ≠ some live := by
  simp only [move, if_pos h, ne_eq, Option.some.injEq]
  intro eq
  have size := List.length_erase_of_mem h
  have pos := List.length_pos_of_mem h
  rw [eq] at size
  omega

def drain : List Nat → List Nat → Bool
  | live, [] => live.isEmpty
  | live, k::ks => if k ∈ live then drain (live.erase k) ks else false

theorem all_consumed {live ops : List Nat} (ok : drain live ops = true) :
    live.Perm ops := by
  induction ops generalizing live with
  | nil => cases live <;> simp_all [drain]
  | cons k ks ih =>
    by_cases h : k ∈ live
    · simp [drain,h] at ok
      exact (List.perm_cons_erase h).trans (List.Perm.cons k (ih ok))
    · simp [drain,h] at ok

-- A path to a leaf is represented by its unique position, independent
-- of the measurement or study. Metadata contributes no positions.
theorem complete {live ops : List Nat} (p : live.Perm ops) :
    drain live ops = true := by
  induction ops generalizing live with
  | nil => have h := p.length_eq; simp at h; simp [h, drain]
  | cons k ks ih =>
    have h : k ∈ live := p.mem_iff.mpr (by simp)
    have rest : (live.erase k).Perm ks := by simpa using p.erase k
    simp [drain, h, ih rest]

theorem exactly {live ops : List Nat} : drain live ops = true ↔ live.Perm ops :=
  ⟨all_consumed, complete⟩

theorem nested {xs ys a b : List Nat} (l : drain xs a = true)
    (r : drain ys b = true) : drain (xs ++ ys) (a ++ b) = true :=
  complete ((all_consumed l).append (all_consumed r))

theorem no_replay {live ops : List Nat} (u : live.Nodup)
    (ok : drain live ops = true) : ops.Nodup :=
  (all_consumed ok).nodup_iff.mp u

-- A guard may observe metadata. For fallback the set of obligations
-- must still be the one the first arm received.
def accepted (live afterGuard yes no : List Nat) : Bool :=
  live == afterGuard && drain live yes && drain live no

theorem fallback {live afterGuard yes no : List Nat}
    (ok : accepted live afterGuard yes no = true) :
    afterGuard = live ∧ afterGuard.Perm no := by
  simp [accepted] at ok
  obtain ⟨⟨rfl,_⟩,h⟩ := ok
  exact ⟨rfl, all_consumed h⟩

theorem either_arm {live afterGuard yes no : List Nat}
    (ok : accepted live afterGuard yes no = true) (guard : Bool) :
    live.Perm (if guard then yes else no) := by
  simp [accepted] at ok
  cases guard
  · exact all_consumed ok.2
  · exact all_consumed ok.1.2

theorem no_guard_move {live remaining yes no : List Nat} {k : Nat}
    (h : k ∈ live) (step : move live k = some remaining) :
    accepted live remaining yes no = false := by
  have ne : live ≠ remaining := by
    intro eq
    rw [← eq] at step
    exact no_partial_move h step
  simp [accepted, ne]

-- Literal checks read metadata only. A failed test skips the guard and
-- continues with the original owners. The last arm is unconditional.
structure Arm where
  tests : List Bool
  guardOK : Bool
  ops : List Nat

def choose : List Arm → List Nat → List Nat
  | [], fallbackOps => fallbackOps
  | a :: rest, fallbackOps =>
    if a.tests.all id && a.guardOK then a.ops else choose rest fallbackOps

theorem failed_field (a : Arm) (rest : List Arm) (last : List Nat)
    (miss : false ∈ a.tests) :
    choose (a :: rest) last = choose rest last := by
  have h : a.tests.all id ≠ true := by
    intro allOK
    exact Bool.false_ne_true (List.all_eq_true.mp allOK false miss)
  simp [choose, h]

theorem chain {live last : List Nat} {arms : List Arm}
    (fallbackOK : drain live last = true)
    (valid : ∀ a ∈ arms, drain live a.ops = true) :
    live.Perm (choose arms last) := by
  induction arms with
  | nil => exact all_consumed fallbackOK
  | cons a rest ih =>
    rw [choose]
    split
    · exact all_consumed (valid a (by simp))
    · exact ih (fun b h => valid b (by simp [h]))

-- Native fixture uses three independent acquisitions with one type.
def rows : IO Unit := do
  for a in [0:3] do
    for b in [0:3] do
      for c in [0:3] do
        let order := [a,b,c]
        let good := accepted [0,1,2] [0,1,2] order [2,1,0]
        let score := order.foldl (fun total x => total*10+2*(x+1)) 0
        IO.println s!"{a} {b} {c} {if good then score else 0}"

-- A test identifies its complete projection path. Equal leaf names
-- under different parents need not observe equal Booleans.
def hit (env : List Nat → Bool) (path : List Nat) (want : Bool) :=
  env path == want

theorem opposite_covers (env : List Nat → Bool) (path : List Nat) (b : Bool) :
    hit env path b || hit env path (!b) := by
  unfold hit
  cases b <;> cases env path <;> decide

theorem different_may_miss {a b : List Nat} (ne : a ≠ b) :
    ∃ env, hit env a true = false ∧ hit env b false = false := by
  refine ⟨fun k => decide (k = b), ?_⟩
  simp [hit, ne]

-- An implicit miss does no work and retains the live outer context.
theorem miss_cannot_consume {live spent : List Nat} {k : Nat}
    (mem : k ∈ live) (step : move live k = some spent) : spent ≠ live := by
  intro eq
  subst spent
  exact no_partial_move mem step

-- A match without an implicit default produces a value exactly when
-- some arm passes both its field tests and its guard. This condition
-- depends on the result obligation even if the selector is copyable.
theorem result_defined_iff {α β : Type} (arms : List (α → Option β)) (x : α) :
    (arms.findSome? (fun arm => arm x)).isSome = true ↔
      ∃ arm ∈ arms, (arm x).isSome = true := by
  induction arms with
  | nil => simp
  | cons a rest ih =>
    cases h : a x <;> simp [List.findSome?, h, ih]

-- Complementary tests use one snapshot. If a failed guard can flip
-- the observed field between those tests, both tests can miss.
theorem guard_can_invalidate_split (path : List Nat) (b : Bool) :
    ∃ before after, hit before path b = false ∧ hit after path (!b) = false := by
  refine ⟨fun _ => !b, fun _ => b, ?_⟩
  cases b <;> simp [hit]

-- A failed guard can change the tag. In contrast, plain tag tests
-- preserve the current state until one accepts. Covering one contiguous
-- segment suffices regardless of mutations in earlier arms.
def dispatch {σ β : Type} : List (σ → Option β × σ) → σ → Option β
  | [], _ => none
  | arm :: rest, x =>
    match arm x with
    | (some value, _) => some value
    | (none, next) => dispatch rest next

def plain {σ β : Type} (test : σ → Option β) (x : σ) : Option β × σ :=
  (test x, x)

theorem segment_hit {σ β : Type} (tests : List (σ → Option β))
    (suffix : List (σ → Option β × σ)) (x : σ)
    (covered : ∃ test ∈ tests, (test x).isSome = true) :
    (dispatch (tests.map plain ++ suffix) x).isSome = true := by
  induction tests with
  | nil => simp at covered
  | cons test rest ih =>
    cases h : test x with
    | some y => simp [dispatch, plain, h]
    | none =>
      simp [dispatch, plain, h]
      apply ih
      obtain ⟨t, ht, ok⟩ := covered
      rcases List.mem_cons.mp ht with rfl | member
      · simp [h] at ok
      · exact ⟨t, member, ok⟩

theorem guard_prefix_total {σ β : Type} (prefixArms suffix : List (σ → Option β × σ))
    (tests : List (σ → Option β)) (covered : ∀ x, ∃ t ∈ tests, (t x).isSome = true)
    (x : σ) :
    (dispatch (prefixArms ++ (tests.map plain ++ suffix)) x).isSome = true := by
  induction prefixArms generalizing x with
  | nil => simpa using segment_hit tests suffix x (covered x)
  | cons arm rest ih =>
    cases h : arm x with
    | mk out next =>
      cases out <;> simp [dispatch, h, ih]

-- A guard on the selected result must not turn refusal into a pattern
-- miss. The outer Option models selection and the inner one permission.
def guardResult {σ β γ : Type} (permit : β → Option γ)
    (arm : σ → Option β × σ) (x : σ) : Option (Option γ) × σ :=
  let (out, next) := arm x
  (out.map permit, next)

theorem check_selected {σ β γ : Type} (permit : β → Option γ)
    (arms : List (σ → Option β × σ)) (x : σ) :
    dispatch (arms.map (guardResult permit)) x = (dispatch arms x).map permit := by
  induction arms generalizing x with
  | nil => rfl
  | cons arm rest ih =>
    cases h : arm x with
    | mk out next =>
      cases out <;> simp [dispatch, guardResult, h, ih]

theorem refusal_stops {σ β γ : Type} (permit : β → Option γ)
    (arm : σ → Option β × σ) (rest : List (σ → Option β × σ)) (x next : σ)
    (v : β) (selected : arm x = (some v, next)) (refused : permit v = none) :
    dispatch ((arm :: rest).map (guardResult permit)) x = some none := by
  rw [check_selected]
  simp [dispatch, selected, refused]

end LinearEvidencePattern
#print axioms LinearEvidencePattern.complete
#print axioms LinearEvidencePattern.exactly
#print axioms LinearEvidencePattern.nested
#print axioms LinearEvidencePattern.no_replay
#print axioms LinearEvidencePattern.fallback
#print axioms LinearEvidencePattern.either_arm
#print axioms LinearEvidencePattern.no_guard_move
#print axioms LinearEvidencePattern.failed_field
#print axioms LinearEvidencePattern.chain
#print axioms LinearEvidencePattern.consumed_once
#print axioms LinearEvidencePattern.siblings
#print axioms LinearEvidencePattern.branch_order
#print axioms LinearEvidencePattern.no_partial_move
#print axioms LinearEvidencePattern.all_consumed
#print axioms LinearEvidencePattern.opposite_covers
#print axioms LinearEvidencePattern.different_may_miss
#print axioms LinearEvidencePattern.miss_cannot_consume
#print axioms LinearEvidencePattern.result_defined_iff
#print axioms LinearEvidencePattern.guard_can_invalidate_split
#print axioms LinearEvidencePattern.segment_hit
#print axioms LinearEvidencePattern.guard_prefix_total
#print axioms LinearEvidencePattern.check_selected
#print axioms LinearEvidencePattern.refusal_stops
