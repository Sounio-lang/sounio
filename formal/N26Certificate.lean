import N26FactorModel

namespace Sounio.N26

inductive Reason where
  | mayDisjoint
  | runtimeDisjoint
  | declared (a : Nat × Nat)
deriving DecidableEq

noncomputable def reasonOf (A : List (Nat × Nat)) (x y : BoundaryInput) : Option Reason :=
  letI := Classical.propDecidable
  if sitesDisjoint x.may y.may then
    some .mayDisjoint
  else if sitesDisjoint x.insts y.insts then
    some .runtimeDisjoint
  else if declared A x y then
    if (x.name, y.name) ∈ A then
      some (.declared (x.name, y.name))
    else
      some (.declared (y.name, x.name))
  else none

def sameAssertion (p a : Nat × Nat) : Prop :=
  p = a ∨ p = (a.2, a.1)

noncomputable def removeAssertion (A : List (Nat × Nat)) (a : Nat × Nat) :
    List (Nat × Nat) :=
  letI := Classical.propDecidable
  match A with
  | [] => []
  | p :: ps =>
      if sameAssertion p a then removeAssertion ps a else p :: removeAssertion ps a

theorem reasonOf_none_iff (A : List (Nat × Nat)) (x y : BoundaryInput) :
    reasonOf A x y = none ↔ boundaryCombine A x y = none := by
  classical
  by_cases hm : sitesDisjoint x.may y.may
  · simp [reasonOf, boundaryCombine, hm]
  by_cases hi : sitesDisjoint x.insts y.insts
  · simp [reasonOf, boundaryCombine, hm, hi]
  by_cases ha : declared A x y
  · by_cases hxy : (x.name, y.name) ∈ A
    · simp [reasonOf, boundaryCombine, hm, hi, ha, hxy]
    · simp [reasonOf, boundaryCombine, hm, hi, ha, hxy]
  · simp [reasonOf, boundaryCombine, hm, hi, ha]

theorem reasonOf_may_iff (A : List (Nat × Nat)) (x y : BoundaryInput) :
    reasonOf A x y = some .mayDisjoint ↔ sitesDisjoint x.may y.may := by
  classical
  by_cases hm : sitesDisjoint x.may y.may
  · simp [reasonOf, hm]
  · by_cases hi : sitesDisjoint x.insts y.insts
    · simp [reasonOf, hm, hi]
    · by_cases ha : declared A x y
      · by_cases hxy : (x.name, y.name) ∈ A <;>
          simp [reasonOf, hm, hi, ha, hxy]
      · simp [reasonOf, hm, hi, ha]

theorem reasonOf_runtime_iff (A : List (Nat × Nat)) (x y : BoundaryInput) :
    reasonOf A x y = some .runtimeDisjoint ↔
      ¬ sitesDisjoint x.may y.may ∧ sitesDisjoint x.insts y.insts := by
  classical
  by_cases hm : sitesDisjoint x.may y.may
  · simp [reasonOf, hm]
  · by_cases hi : sitesDisjoint x.insts y.insts
    · simp [reasonOf, hm, hi]
    · by_cases ha : declared A x y
      · by_cases hxy : (x.name, y.name) ∈ A <;>
          simp [reasonOf, hm, hi, ha, hxy]
      · simp [reasonOf, hm, hi, ha]

theorem reasonOf_declared_shape (A : List (Nat × Nat)) (x y : BoundaryInput)
    (a : Nat × Nat) (h : reasonOf A x y = some (.declared a)) :
    (a = (x.name, y.name) ∧ (x.name, y.name) ∈ A) ∨
      (a = (y.name, x.name) ∧ (y.name, x.name) ∈ A) := by
  classical
  by_cases hm : sitesDisjoint x.may y.may
  · simp [reasonOf, hm] at h
  by_cases hi : sitesDisjoint x.insts y.insts
  · simp [reasonOf, hm, hi] at h
  by_cases ha : declared A x y
  · by_cases hxy : (x.name, y.name) ∈ A
    · simp [reasonOf, hm, hi, ha, hxy] at h
      exact Or.inl ⟨h.symm, hxy⟩
    · simp [reasonOf, hm, hi, ha, hxy] at h
      change (x.name, y.name) ∈ A ∨ (y.name, x.name) ∈ A at ha
      exact Or.inr ⟨h.symm, ha.resolve_left hxy⟩
  · simp [reasonOf, hm, hi, ha] at h

theorem removeAssertion_mem_iff (A : List (Nat × Nat)) (a p : Nat × Nat) :
    p ∈ removeAssertion A a ↔ p ∈ A ∧ ¬ sameAssertion p a := by
  classical
  induction A with
  | nil => simp [removeAssertion]
  | cons q qs ih =>
    by_cases hq : sameAssertion q a
    · have hrem : removeAssertion (q :: qs) a = removeAssertion qs a := by
        simp [removeAssertion, hq]
      rw [hrem, ih]
      simp only [List.mem_cons]
      constructor
      · intro h
        exact ⟨Or.inr h.1, h.2⟩
      · rintro ⟨h | h, hp⟩
        · exact (hp (h ▸ hq)).elim
        · exact ⟨h, hp⟩
    · have hrem : removeAssertion (q :: qs) a = q :: removeAssertion qs a := by
        simp [removeAssertion, hq]
      rw [hrem]
      simp only [List.mem_cons]
      rw [ih]
      constructor
      · intro h
        rcases h with h | ⟨h, hp⟩
        · exact ⟨Or.inl h, by intro hq'; exact hq (h ▸ hq')⟩
        · exact ⟨Or.inr h, hp⟩
      · rintro ⟨h | h, hp⟩
        · exact Or.inl h
        · exact Or.inr ⟨h, hp⟩

theorem not_declared_removed (A : List (Nat × Nat)) (a : Nat × Nat)
    (x y : BoundaryInput)
    (hshape : (a = (x.name, y.name) ∧ (x.name, y.name) ∈ A) ∨
      (a = (y.name, x.name) ∧ (y.name, x.name) ∈ A)) :
    ¬ declared (removeAssertion A a) x y := by
  classical
  intro hdecl
  change (x.name, y.name) ∈ removeAssertion A a ∨
    (y.name, x.name) ∈ removeAssertion A a at hdecl
  rcases hshape with hxy | hyx
  · rcases hdecl with hdecl | hdecl
    · have hmem := (removeAssertion_mem_iff A a _).mp hdecl
      exact hmem.2 (Or.inl (hxy.1 ▸ rfl))
    · have hmem := (removeAssertion_mem_iff A a _).mp hdecl
      exact hmem.2 (Or.inr (hxy.1 ▸ rfl))
  · rcases hdecl with hdecl | hdecl
    · have hmem := (removeAssertion_mem_iff A a _).mp hdecl
      exact hmem.2 (Or.inr (hyx.1 ▸ rfl))
    · have hmem := (removeAssertion_mem_iff A a _).mp hdecl
      exact hmem.2 (Or.inl (hyx.1 ▸ rfl))

theorem reasonOf_restrict (A B : List (Nat × Nat)) (x y : BoundaryInput)
    (r : Reason) (hsub : ∀ p ∈ B, p ∈ A)
    (hr : reasonOf A x y = some r)
    (hused : ∀ a, r = .declared a → a ∈ B) :
    reasonOf B x y = some r := by
  classical
  cases r with
  | mayDisjoint =>
    have hm := (reasonOf_may_iff A x y).mp hr
    simp [reasonOf, hm]
  | runtimeDisjoint =>
    have hri := (reasonOf_runtime_iff A x y).mp hr
    simp [reasonOf, hri.1, hri.2]
  | declared a =>
    have hshape := reasonOf_declared_shape A x y a hr
    have hm : ¬ sitesDisjoint x.may y.may := by
      intro hm
      have hmay : reasonOf A x y = some .mayDisjoint :=
        (reasonOf_may_iff A x y).mpr hm
      rw [hr] at hmay
      simpa using hmay
    have hi : ¬ sitesDisjoint x.insts y.insts := by
      intro hi
      have hrt : reasonOf A x y = some .runtimeDisjoint :=
        (reasonOf_runtime_iff A x y).mpr ⟨hm, hi⟩
      rw [hr] at hrt
      simpa using hrt
    rcases hshape with hxy | hyx
    · have hmem : (x.name, y.name) ∈ B := by
        rw [← hxy.1]
        exact hused a rfl
      simp [reasonOf, hm, hi, hmem]
      exact ⟨Or.inl hmem, hxy.1.symm⟩
    · have hmem : (y.name, x.name) ∈ B := by
        rw [← hyx.1]
        exact hused a rfl
      by_cases hfirst : (x.name, y.name) ∈ B
      · have hfirstA := hsub _ hfirst
        have heq : (x.name, y.name) = a := by
          simpa [reasonOf, hm, hi, hfirstA, declared] using hr
        simp [reasonOf, hm, hi, hfirst]
        exact ⟨Or.inl hfirst, heq⟩
      · simp [reasonOf, hm, hi, hfirst, hmem]
        exact ⟨Or.inr hmem, hyx.1.symm⟩

abbrev Program := List (BoundaryInput × BoundaryInput)

def assertionOf : Option Reason → List (Nat × Nat)
  | some (.declared a) => [a]
  | _ => []

noncomputable def run (A : List (Nat × Nat)) : Program →
    Option (List FactoredValue × List (Nat × Nat))
  | [] => some ([], [])
  | (x, y) :: steps =>
      match boundaryCombine A x y, run A steps with
      | some v, some (vs, used) =>
          some (v :: vs, dedup (assertionOf (reasonOf A x y) ++ used))
      | _, _ => none

theorem run_restrict :
    ∀ (A B : List (Nat × Nat)) (steps : Program) (vs : List FactoredValue)
      (u : List (Nat × Nat)),
      run A steps = some (vs, u) →
      (∀ p ∈ B, p ∈ A) →
      (∀ p ∈ u, p ∈ B) →
      run B steps = some (vs, u) := by
  intro A B steps
  induction steps with
  | nil =>
    intro vs u h hsub hu
    simp [run] at h ⊢
    cases h
    exact ⟨by assumption, by assumption⟩
  | cons xy rest ih =>
    rcases xy with ⟨x, y⟩
    intro vs u h hsub hu
    simp only [run] at h ⊢
    cases hbcA : boundaryCombine A x y with
    | none => simp [hbcA] at h
    | some v =>
      cases hrestA : run A rest with
      | none => simp [hbcA, hrestA] at h
      | some pair =>
        rcases pair with ⟨vtail, utail⟩
        cases hreason : reasonOf A x y with
        | none =>
          have hnone : reasonOf A x y ≠ none := by
            intro hnone
            have hbcNone := (reasonOf_none_iff A x y).mp hnone
            rw [hbcA] at hbcNone
            contradiction
          exact (hnone hreason).elim
        | some r =>
          simp [hbcA, hrestA, hreason] at h
          rcases h with ⟨rfl, rfl⟩
          have husedB : ∀ a, r = .declared a → a ∈ B := by
            intro a ha
            cases r with
            | mayDisjoint => cases ha
            | runtimeDisjoint => cases ha
            | declared b =>
              cases ha
              apply hu
              apply (mem_dedup a _).mpr
              exact List.mem_append_left _ (by simp [assertionOf])
          have hrunTail := ih vtail utail hrestA hsub (by
            intro a ha
            apply hu
            apply (mem_dedup a _).mpr
            exact List.mem_append_right _ ha)
          have hsubReason := reasonOf_restrict A B x y r hsub (by simpa [hreason]) husedB
          have hbcB0 : boundaryCombine B x y =
              some (linearized 1 x.value 1 y.value) := by
            cases r with
            | mayDisjoint =>
              exact t3c_accepts_may_disjoint B x y
                ((reasonOf_may_iff B x y).mp (by simpa using hsubReason))
            | runtimeDisjoint =>
              exact t3c_accepts_runtime_disjoint B x y
                ((reasonOf_runtime_iff B x y).mp (by simpa using hsubReason)).2
            | declared a =>
              have hs := reasonOf_declared_shape B x y a (by simpa using hsubReason)
              exact t3c_accepts_declared B x y (by
                rcases hs with hs | hs
                · exact Or.inl hs.2
                · exact Or.inr hs.2)
          have hbcA' : boundaryCombine A x y =
              some (linearized 1 x.value 1 y.value) := by
            cases r with
            | mayDisjoint =>
              exact t3c_accepts_may_disjoint A x y
                ((reasonOf_may_iff A x y).mp (by simpa [hreason]))
            | runtimeDisjoint =>
              exact t3c_accepts_runtime_disjoint A x y
                ((reasonOf_runtime_iff A x y).mp (by simpa [hreason])).2
            | declared a =>
              have hs := reasonOf_declared_shape A x y a (by simpa [hreason])
              exact t3c_accepts_declared A x y (by
                rcases hs with hs | hs
                · exact Or.inl hs.2
                · exact Or.inr hs.2)
          rw [hbcA'] at hbcA
          cases hbcA
          simp [hbcB0, hrunTail, hsubReason]

theorem run_used_subset :
    ∀ (A : List (Nat × Nat)) (steps : Program) (vs : List FactoredValue)
      (u : List (Nat × Nat)),
      run A steps = some (vs, u) → ∀ p ∈ u, p ∈ A := by
  intro A steps
  induction steps with
  | nil =>
    intro vs u h p hp
    simp [run] at h
    rcases h with ⟨rfl, rfl⟩
    simp at hp
  | cons xy rest ih =>
    rcases xy with ⟨x, y⟩
    intro vs u h p hp
    cases hbcA : boundaryCombine A x y with
    | none => simp [run, hbcA] at h
    | some v =>
      cases hrestA : run A rest with
      | none => simp [run, hbcA, hrestA] at h
      | some pair =>
        rcases pair with ⟨vtail, utail⟩
        cases hreason : reasonOf A x y with
        | none =>
          have hnone : reasonOf A x y ≠ none := by
            intro hnone
            have hbcNone := (reasonOf_none_iff A x y).mp hnone
            rw [hbcA] at hbcNone
            contradiction
          exact (hnone hreason).elim
        | some r =>
          simp [run, hbcA, hrestA, hreason] at h
          rcases h with ⟨rfl, rfl⟩
          have hp' := (mem_dedup p _).mp hp
          rcases List.mem_append.mp hp' with hp' | hp'
          · cases r with
            | mayDisjoint => simp [assertionOf] at hp'
            | runtimeDisjoint => simp [assertionOf] at hp'
            | declared a =>
              simp [assertionOf] at hp'
              have hs := reasonOf_declared_shape A x y a (by simpa [hreason])
              rcases hs with hs | hs
              · rw [hp', hs.1]
                exact hs.2
              · rw [hp', hs.1]
                exact hs.2
          · exact ih vtail utail hrestA p hp'

theorem reasonOf_declared_not_disjoint (A : List (Nat × Nat))
    (x y : BoundaryInput) (a : Nat × Nat)
    (h : reasonOf A x y = some (.declared a)) :
    ¬ sitesDisjoint x.may y.may ∧ ¬ sitesDisjoint x.insts y.insts := by
  constructor
  · intro hm
    have hmay : reasonOf A x y = some .mayDisjoint :=
      (reasonOf_may_iff A x y).mpr hm
    rw [h] at hmay
    simpa using hmay
  · intro hi
    have hrt : reasonOf A x y = some .runtimeDisjoint :=
      (reasonOf_runtime_iff A x y).mpr ⟨(by
        intro hm
        have hmay : reasonOf A x y = some .mayDisjoint :=
          (reasonOf_may_iff A x y).mpr hm
        rw [h] at hmay
        simpa using hmay), hi⟩
    rw [h] at hrt
    simpa using hrt

theorem T4a_sufficiency (A : List (Nat × Nat)) (steps : Program)
    (vs : List FactoredValue) (u : List (Nat × Nat))
    (h : run A steps = some (vs, u)) :
    run u steps = some (vs, u) := by
  exact run_restrict A u steps vs u h (run_used_subset A steps vs u h) (by
    intro p hp
    exact hp)

theorem T4b_no_padding (A : List (Nat × Nat)) (steps : Program)
    (vs : List FactoredValue) (u : List (Nat × Nat))
    (h : run A steps = some (vs, u)) :
    ∀ a ∈ u, ∃ (x y : BoundaryInput),
      ((x, y) : BoundaryInput × BoundaryInput) ∈ steps ∧
      reasonOf A x y = some (.declared a) ∧
      ¬ sitesDisjoint x.may y.may ∧ ¬ sitesDisjoint x.insts y.insts := by
  revert vs u
  induction steps with
  | nil =>
    intro vs u h a ha
    simp [run] at h
    rcases h with ⟨rfl, rfl⟩
    simp at ha
  | cons xy rest ih =>
    rcases xy with ⟨x, y⟩
    intro vs u h a ha
    cases hbcA : boundaryCombine A x y with
    | none => simp [run, hbcA] at h
    | some v =>
      cases hrestA : run A rest with
      | none => simp [run, hbcA, hrestA] at h
      | some pair =>
        rcases pair with ⟨vtail, utail⟩
        cases hreason : reasonOf A x y with
        | none =>
          have hnone : reasonOf A x y ≠ none := by
            intro hnone
            have hbcNone := (reasonOf_none_iff A x y).mp hnone
            rw [hbcA] at hbcNone
            contradiction
          exact (hnone hreason).elim
        | some r =>
          simp [run, hbcA, hrestA, hreason] at h
          rcases h with ⟨rfl, rfl⟩
          have ha' := (mem_dedup a _).mp ha
          rcases List.mem_append.mp ha' with ha' | ha'
          · cases r with
            | mayDisjoint => simp [assertionOf] at ha'
            | runtimeDisjoint => simp [assertionOf] at ha'
            | declared b =>
              simp [assertionOf] at ha'
              refine ⟨x, y, by simp, ?_, ?_, ?_⟩
              · rw [ha']
                exact hreason
              · exact (reasonOf_declared_not_disjoint A x y b hreason).1
              · exact (reasonOf_declared_not_disjoint A x y b hreason).2
          · rcases ih vtail utail hrestA a ha' with ⟨x', y', hmem', hr', hmay', hrun'⟩
            exact ⟨x', y', by simp [hmem'], hr', hmay', hrun'⟩

theorem run_none_of_refused_step (A : List (Nat × Nat)) :
    ∀ (steps : Program) (x y : BoundaryInput),
      (x, y) ∈ steps → boundaryCombine A x y = none → run A steps = none := by
  intro steps
  induction steps with
  | nil =>
    intro x y hmem hnone
    simp at hmem
  | cons xy rest ih =>
    rcases xy with ⟨z, w⟩
    intro x y hmem hnone
    rcases (List.mem_cons.mp hmem) with hmem | hmem
    · cases hmem
      simp [run, hnone]
    · cases hhead : boundaryCombine A z w with
      | none => simp [run, hhead]
      | some v =>
        have hrestNone := ih x y hmem hnone
        simp [run, hhead, hrestNone]

theorem T4c_dependence (A : List (Nat × Nat)) (steps : Program)
    (vs : List FactoredValue) (u : List (Nat × Nat))
    (h : run A steps = some (vs, u)) :
    ∀ a ∈ u, run (removeAssertion A a) steps = none := by
  intro a ha
  rcases T4b_no_padding A steps vs u h a ha with
    ⟨x, y, hstep, hreason, hmay, hruntime⟩
  have hshape := reasonOf_declared_shape A x y a hreason
  have hnotdecl : ¬ declared (removeAssertion A a) x y :=
    not_declared_removed A a x y hshape
  have hnone : boundaryCombine (removeAssertion A a) x y = none :=
    t3c_refuses_without_reason (removeAssertion A a) x y hmay hruntime hnotdecl
  exact run_none_of_refused_step (removeAssertion A a) steps x y hstep hnone


structure Cert (Outcome : Type) where
  outcomes : List Outcome
  used : List (Nat × Nat)

noncomputable def certify {Outcome : Type} (judge : FactoredValue → Outcome)
    (A : List (Nat × Nat)) (steps : Program) : Option (Cert Outcome) :=
  match run A steps with
  | none => none
  | some (vs, used) => some { outcomes := vs.map judge, used := used }

noncomputable def check {Outcome : Type} [DecidableEq Outcome]
    (judge : FactoredValue → Outcome) (steps : Program) (cert : Cert Outcome) : Bool :=
  match run cert.used steps with
  | none => false
  | some (vs, used) => decide (vs.map judge = cert.outcomes ∧ used = cert.used)

theorem T4d_checker_sound {Outcome : Type} [DecidableEq Outcome]
    (judge : FactoredValue → Outcome) (A : List (Nat × Nat)) (steps : Program)
    (c : Cert Outcome)
    (hcert : certify judge A steps = some c) :
    check judge steps c = true := by
  cases hrun : run A steps with
  | none => simp [certify, hrun] at hcert
  | some pair =>
    rcases pair with ⟨vs, u⟩
    have hc : { outcomes := vs.map judge, used := u } = c := by
      apply Option.some.inj
      simpa [certify, hrun] using hcert
    subst c
    have hstable := T4a_sufficiency A steps vs u hrun
    simp [check, hstable]

theorem T4d_checker_complete {Outcome : Type} [DecidableEq Outcome]
    (judge : FactoredValue → Outcome) (steps : Program) (c : Cert Outcome)
    (hcheck : check judge steps c = true) :
    ∃ (A : List (Nat × Nat)) (vs : List FactoredValue) (u : List (Nat × Nat)),
      run A steps = some (vs, u) ∧
      certify judge A steps = some c ∧
      c.outcomes = vs.map judge := by
  cases hrun : run c.used steps with
  | none => simp [check, hrun] at hcheck
  | some pair =>
    rcases pair with ⟨vs, u⟩
    have hparts : vs.map judge = c.outcomes ∧ u = c.used := by
      simpa [check, hrun] using hcheck
    rcases hparts with ⟨hout, hused⟩
    refine ⟨c.used, vs, c.used, ?_, ?_, ?_⟩
    · simpa [hused] using hrun
    · simp [certify, hrun, hused, hout]
    · exact hout.symm

def W4Steps : Program := [(boundaryOne, boundaryTwo)]

def W4Judge : FactoredValue → Nat := fun v => v.label

def W4Outcome : Nat := (linearized 1 boundaryOne.value 1 boundaryTwo.value).label

def W4Cert : Cert Nat :=
  { outcomes := [W4Outcome]
    used := [(1, 2)] }

def W4Forged : Cert Nat :=
  { outcomes := [W4Outcome]
    used := [] }

theorem W4 :
    certify W4Judge [(1, 2)] W4Steps = some W4Cert ∧
      check W4Judge W4Steps W4Cert = true ∧
      run [] W4Steps = none ∧
      check W4Judge W4Steps W4Forged = false := by
  have hdecl : declared [(1, 2)] boundaryOne boundaryTwo := by
    left
    simp [boundaryOne, boundaryTwo]
  have hnot : ¬ sitesDisjoint [1, 2] [1, 2] := by
    intro hs
    exact (hs 1 (by simp)) (by simp)
  have hreason : reasonOf [(1, 2)] boundaryOne boundaryTwo = some (.declared (1, 2)) := by
    simp [reasonOf, boundaryOne, boundaryTwo, declared, hnot]
  have hbc := t3c_accepts_declared [(1, 2)] boundaryOne boundaryTwo hdecl
  have hrun : run [(1, 2)] W4Steps =
      some ([linearized 1 boundaryOne.value 1 boundaryTwo.value], [(1, 2)]) := by
    change (match boundaryCombine [(1, 2)] boundaryOne boundaryTwo, some ([], []) with
      | some v, some (vs, used) =>
          some (v :: vs, dedup (assertionOf (reasonOf [(1, 2)] boundaryOne boundaryTwo) ++ used))
      | _, _ => none) = _
    rw [hbc, hreason]
    simp [assertionOf, dedup]
  have hrunNone : run [] W4Steps = none := by
    simp [run, W4Steps, W3_refused]
  have hcert : certify W4Judge [(1, 2)] W4Steps = some W4Cert := by
    simp [certify, hrun, W4Cert, W4Outcome, W4Judge]
  refine ⟨hcert, ?_, hrunNone, ?_⟩
  · exact T4d_checker_sound W4Judge [(1, 2)] W4Steps W4Cert hcert
  · simp [check, W4Forged, hrunNone]

end Sounio.N26
