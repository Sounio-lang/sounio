import N26FactorModel

namespace Sounio.N26

variable {registry : SourceRegistry}

/-- A verdict records only the evidence needed to admit its own boundary sum. -/
structure Verdict (Outcome : Type) where
  outcome : Outcome
  used : List Assertion
deriving DecidableEq

noncomputable def usedFor (A : Authority) (x y : BoundaryInput registry) : List Assertion :=
  letI := Classical.propDecidable
  if InferredDisjoint x y then [] else requiredAssertions A x y

noncomputable def certifyStep {Outcome : Type} (judge : FactoredValue → Outcome)
    (A : Authority) (history : List ScopeEvent) (x y : BoundaryInput registry) : Option (Verdict Outcome) :=
  (boundaryCombine A history x y).map fun v => ⟨judge v, usedFor A x y⟩

theorem certifyStep_some {Outcome : Type} (judge : FactoredValue → Outcome)
    (A : Authority) (history : List ScopeEvent) (x y : BoundaryInput registry) (v : Verdict Outcome) :
    certifyStep judge A history x y = some v ↔
      Admission A history x y ∧ v = ⟨judge (linearized 1 x.value 1 y.value), usedFor A x y⟩ := by
  classical
  by_cases h : Admission A history x y <;> simp [certifyStep, boundaryCombine, h, eq_comm]

theorem certifyStep_none {Outcome : Type} (judge : FactoredValue → Outcome)
    (A : Authority) (history : List ScopeEvent) (x y : BoundaryInput registry) :
    certifyStep judge A history x y = none ↔ ¬ Admission A history x y := by
  simp [certifyStep, t3c_none_iff]

def authorityFrom (used : List Assertion) : Authority := fun p =>
  (used.find? fun a => decide (a.pair = p)).map Assertion.scope

theorem authorityFrom_agrees (A : Authority) (used : List Assertion)
    (h : ∀ a ∈ used, authorised A a) (a : Assertion) (ha : a ∈ used) :
    authorityFrom used a.pair = A a.pair := by
  unfold authorityFrom
  cases hf : used.find? (fun b => decide (b.pair = a.pair)) with
  | none =>
    have hn := List.find?_eq_none.mp hf
    simpa using hn a ha
  | some b =>
    have he : b.pair = a.pair := of_decide_eq_true (List.find?_some (p := fun b => decide (Assertion.pair b = a.pair)) hf)
    have hb := h b (List.mem_of_find?_eq_some hf)
    simpa [authorised, he] using hb.symm

theorem T4b_no_padding {Outcome : Type} (judge : FactoredValue → Outcome)
    (A : Authority) (history : List ScopeEvent) (x y : BoundaryInput registry) (v : Verdict Outcome)
    (h : certifyStep judge A history x y = some v) :
    (v.used.map Assertion.pair).Nodup ∧
      (∀ a ∈ v.used, a.usable A history) ∧
      (∀ a, a ∈ v.used ↔ ¬ InferredDisjoint x y ∧ a ∈ requiredAssertions A x y) := by
  obtain ⟨ha, rfl⟩ := (certifyStep_some judge A history x y v).mp h
  by_cases hd : InferredDisjoint x y
  · simp [usedFor, hd]
  · have hn : ((requiredAssertions A x y).map Assertion.pair) = candidatePairs x y := by
      simp [requiredAssertions, List.map_map, Function.comp_def, bindAssertion]
    simp only [usedFor, hd, if_false, hn, not_false_eq_true, true_and]
    exact ⟨nodup_dedup _, ha.2.resolve_left hd, fun _ => trivial⟩

theorem T4a_sufficiency {Outcome : Type} (judge : FactoredValue → Outcome)
    (A : Authority) (history : List ScopeEvent) (x y : BoundaryInput registry) (v : Verdict Outcome)
    (h : certifyStep judge A history x y = some v) :
    certifyStep judge (authorityFrom v.used) history x y = some v := by
  have hused := (T4b_no_padding judge A history x y v h).2
  obtain ⟨ha, hv⟩ := (certifyStep_some judge A history x y v).mp h
  apply (certifyStep_some ..).2
  by_cases hd : InferredDisjoint x y
  · exact ⟨⟨ha.1, Or.inl hd⟩, by simpa [usedFor, hd] using hv⟩
  · have he (p : SourcePair) (hp : p ∈ candidatePairs x y) :
        authorityFrom v.used p = A p := by
      have hm := List.mem_map_of_mem (f := bindAssertion A) hp
      have hu := (hused.2 _).2 ⟨hd, hm⟩
      exact authorityFrom_agrees A v.used (fun a ha => (hused.1 a ha).1) _ hu
    have hr : requiredAssertions (authorityFrom v.used) x y = requiredAssertions A x y := by
      apply List.map_congr_left
      intro p hp
      simp [bindAssertion, he p hp]
    refine ⟨⟨ha.1, Or.inr ?_⟩, by simpa [usedFor, hd, hr] using hv⟩
    intro a hm
    rw [hr] at hm
    have hu := hused.1 a ((hused.2 a).2 ⟨hd, hm⟩)
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hm
    exact ⟨by simpa only [authorised, bindAssertion, he p hp] using hu.1, hu.2⟩

def eraseAssertion (A : Authority) (a : Assertion) : Authority :=
  fun p => if p = a.pair then none else A p

theorem T4c_dependence {Outcome : Type} (judge : FactoredValue → Outcome)
    (A : Authority) (history : List ScopeEvent) (x y : BoundaryInput registry)
    (v : Verdict Outcome) (a : Assertion)
    (h : certifyStep judge A history x y = some v) (hm : a ∈ v.used) :
    certifyStep judge (eraseAssertion A a) history x y = none := by
  have hused := (T4b_no_padding judge A history x y v h).2
  obtain ⟨hd, hc⟩ := (hused.2 a).1 hm
  apply (certifyStep_none ..).2
  intro ha
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hc
  have hnew := ha.2.resolve_left hd _ (List.mem_map_of_mem (f := bindAssertion (eraseAssertion A _)) hp)
  simp [Assertion.usable, authorised, bindAssertion, eraseAssertion] at hnew

structure Step (registry : SourceRegistry) where
  events : List ScopeEvent
  left : BoundaryInput registry
  right : BoundaryInput registry

abbrev Program (registry : SourceRegistry) := List (Step registry)
abbrev Cert (Outcome : Type) := List (Verdict Outcome)

noncomputable def certify {Outcome : Type} (judge : FactoredValue → Outcome) (A : Authority) :
    List ScopeEvent → Program registry → Option (Cert Outcome)
  | _, [] => some []
  | history, step :: steps => do
    let now := history ++ step.events
    let v ← certifyStep judge A now step.left step.right
    let vs ← certify judge A now steps
    return v :: vs

-- The program and authority are trusted inputs. Checking keeps the verdicts
-- aligned with the supplied steps, including their scope transitions.
noncomputable def check {Outcome : Type} [DecidableEq Outcome]
    (judge : FactoredValue → Outcome) (A : Authority) :
    List ScopeEvent → Program registry → Cert Outcome → Bool
  | _, [], [] => true
  | history, step :: steps, v :: vs =>
    let now := history ++ step.events
    decide (certifyStep judge A now step.left step.right = some v) && check judge A now steps vs
  | _, _, _ => false

theorem T4d_check_iff {Outcome : Type} [DecidableEq Outcome]
    (judge : FactoredValue → Outcome) (A : Authority) (history : List ScopeEvent)
    (steps : Program registry) (c : Cert Outcome) :
    check judge A history steps c = true ↔ certify judge A history steps = some c := by
  induction steps generalizing history c with
  | nil => cases c <;> simp [check, certify]
  | cons step steps ih =>
    cases hs : certifyStep judge A (history ++ step.events) step.left step.right
    · cases c <;> simp [check, certify, hs]
    · rename_i v
      cases ht : certify judge A (history ++ step.events) steps
      · cases c <;> simp [check, certify, hs, ih, ht]
      · cases c <;> simp [check, certify, hs, ih, ht]

theorem T4d_checker_sound {Outcome : Type} [DecidableEq Outcome]
    (judge : FactoredValue → Outcome) (A : Authority) (history : List ScopeEvent)
    (steps : Program registry) (c : Cert Outcome) (h : check judge A history steps c = true) :
    certify judge A history steps = some c :=
  (T4d_check_iff judge A history steps c).1 h

theorem T4d_checker_complete {Outcome : Type} [DecidableEq Outcome]
    (judge : FactoredValue → Outcome) (A : Authority) (history : List ScopeEvent)
    (steps : Program registry) (c : Cert Outcome) (h : certify judge A history steps = some c) :
    check judge A history steps c = true :=
  (T4d_check_iff judge A history steps c).2 h

theorem certify_authorised {Outcome : Type} (judge : FactoredValue → Outcome)
    (A : Authority) (history : List ScopeEvent) (steps : Program registry) (c : Cert Outcome)
    (h : certify judge A history steps = some c) :
    ∀ v ∈ c, ∀ a ∈ v.used, authorised A a := by
  induction steps generalizing history c with
  | nil =>
    have hc : [] = c := by simpa [certify] using h
    subst c
    simp
  | cons step steps ih =>
    cases hs : certifyStep judge A (history ++ step.events) step.left step.right with
    | none => simp [certify, hs] at h
    | some v =>
      cases ht : certify judge A (history ++ step.events) steps with
      | none => simp [certify, hs, ht] at h
      | some vs =>
        have hc : v :: vs = c := by simpa [certify, hs, ht] using h
        subst c
        intro w hw a ha
        rcases List.mem_cons.mp hw with rfl | hw
        · exact ((T4b_no_padding judge A _ _ _ _ hs).2.1 a ha).1
        · exact ih _ _ ht w hw a ha

theorem checker_rejects_unauthorised {Outcome : Type} [DecidableEq Outcome]
    (judge : FactoredValue → Outcome) (A : Authority) (history : List ScopeEvent)
    (steps : Program registry) (c : Cert Outcome) (v : Verdict Outcome) (a : Assertion)
    (hv : v ∈ c) (ha : a ∈ v.used) (hu : ¬ authorised A a) :
    check judge A history steps c = false := by
  cases hc : check judge A history steps c
  · rfl
  · exact False.elim (hu (certify_authorised judge A history steps c
      (T4d_checker_sound judge A history steps c hc) v hv a ha))

def W4Steps : Program boundaryRegistry := [⟨[.enter 7], boundaryOne, boundaryTwo⟩, ⟨[.close 7], exactOne, exactTwo⟩]
def W4Judge : FactoredValue → Nat := fun v => v.label
def W4Cert : Cert Nat := [⟨W4Judge W3Output, [W3Assertion]⟩, ⟨W4Judge W3Output, []⟩]

theorem W4 : certify W4Judge W3Authority [] W4Steps = some W4Cert ∧
    check W4Judge W3Authority [] W4Steps W4Cert = true := by
  have hfirst : certifyStep W4Judge W3Authority [.enter 7] boundaryOne boundaryTwo =
      some ⟨W4Judge W3Output, [W3Assertion]⟩ := by
    rw [certifyStep, W3_asserted]
    simp [usedFor, W3_not_inferred, requiredAssertions, W3_candidates,
      bindAssertion, W3Authority, singletonAuthority, W3Assertion]
  have hsecond : certifyStep W4Judge W3Authority [.enter 7, .close 7] exactOne exactTwo =
      some ⟨W4Judge W3Output, []⟩ := by
    apply (certifyStep_some ..).2
    have hd : InferredDisjoint exactOne exactTwo := Or.inr (by
      simp [exactOne, exactTwo, singletonInput, sitesDisjoint])
    exact ⟨⟨by decide, Or.inl hd⟩, by simp [usedFor, hd]; rfl⟩
  have h : certify W4Judge W3Authority [] W4Steps = some W4Cert := by
    simp [certify, W4Steps, W4Cert, hfirst, hsecond]
  exact ⟨h, T4d_checker_complete W4Judge W3Authority [] W4Steps W4Cert h⟩

theorem W4_unauthorised : check W4Judge (fun _ => none) [] W4Steps W4Cert = false := by
  apply checker_rejects_unauthorised W4Judge _ _ _ _ ⟨W4Judge W3Output, [W3Assertion]⟩ W3Assertion
  · simp [W4Cert]
  · simp
  · simp [authorised]

theorem W4_missing_evidence :
    check W4Judge W3Authority [] W4Steps
      [⟨W4Judge W3Output, []⟩, ⟨W4Judge W3Output, []⟩] = false := by
  cases hc : check W4Judge W3Authority [] W4Steps
      [⟨W4Judge W3Output, []⟩, ⟨W4Judge W3Output, []⟩]
  · rfl
  · have he := (W4.1).symm.trans (T4d_checker_sound W4Judge W3Authority [] W4Steps _ hc)
    simp [W4Cert] at he

theorem W4_reversed :
    certifyStep W4Judge W3Authority [.enter 7] boundaryTwo boundaryOne =
      some ⟨W4Judge W3Output, [W3Assertion]⟩ := by
  have hp : candidatePairs boundaryTwo boundaryOne = [W3Pair] := by decide
  have hi : ¬ InferredDisjoint boundaryTwo boundaryOne := by
    simp [InferredDisjoint, boundaryOne, boundaryTwo, singletonInput, boundarySourceOne,
      boundarySourceTwo, sitesDisjoint]
  apply (certifyStep_some ..).2
  constructor
  · refine ⟨by decide, Or.inr ?_⟩
    simp [declared, requiredAssertions, hp, bindAssertion, W3Authority, singletonAuthority,
      W3Assertion, Assertion.usable, authorised, ScopeOpen, W3Pair, SourcePair.ofIds]
  · simp [usedFor, hi, requiredAssertions, hp, bindAssertion, W3Authority, singletonAuthority,
      W3Assertion]
    rfl

end Sounio.N26
