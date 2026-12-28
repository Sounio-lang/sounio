import OntologyELPlusClosureComplete

/-!
The numeric annotation belongs to the source prediction. A conditional
EL+ consequence inherits this evidence, without a probabilistic update.
The auxiliary profile and the predicted class are separate observations.
-/
namespace Sounio.ConditionalEvidence
open Sounio.OntologyELPlus

structure Evidence (α : Type) where
  sample : Nat
  score : α
  uncertainty : α

variable {n m : Nat} {α : Type}

/-- A trace of successful EL+ queries. The root premise is an assumption.
    There is no rule to assert it unconditionally or change its evidence. -/
inductive Trace (t : List (AxiomP (Fin n) (Fin m)))
    (root : Concept (Fin n) (Fin m)) (source : Evidence α) :
    Concept (Fin n) (Fin m) → Evidence α → Prop where
  | premise : Trace t root source root source
  | infer {c d e} : Trace t root source c e →
      subBPlusC t c d = true → Trace t root source d e

/-- Any finite chain preserves the complete original record, and each
    conclusion holds conditionally in every interpretation satisfying t. -/
theorem trace_sound {t : List (AxiomP (Fin n) (Fin m))}
    {root goal : Concept (Fin n) (Fin m)} {source out : Evidence α}
    {ι : Type} {I : Fin n → ι → Prop} {IR : Fin m → ι → ι → Prop}
    (h : Trace t root source goal out) (model : SatisfiesP I IR t) :
    out = source ∧ ∀ x, meaning I IR root x → meaning I IR goal x := by
  induction h with
  | premise => exact ⟨rfl, fun _ hx => hx⟩
  | infer _ step ih =>
    exact ⟨ih.1, fun x hx => der_sound (subBPlusC_sound step) model x (ih.2 x hx)⟩

inductive Logical where
  | unknown | entailed | conflict
  deriving DecidableEq

structure Decision (α : Type) where
  evidence : Evidence α
  logic : Logical
  uncertain : Bool
  abstain : Bool

/-- The caller supplies the numeric margin test. Logic has no access
    to a function that could rewrite the numeric fields. -/
def gate (e : Evidence α) (useU useLogic weak : Bool) (status : Logical) : Decision α :=
  let logic := if useLogic then status else Logical.unknown
  ⟨e, logic, weak, (logic == .conflict) || (useU && weak)⟩

theorem gate_preserves (e : Evidence α) (a b w : Bool) (s : Logical) :
    (gate e a b w s).evidence = e ∧ (gate e a b w s).uncertain = w :=
  ⟨rfl, rfl⟩

theorem weak_veto (e : Evidence α) (b : Bool) (s : Logical) :
    (gate e true b true s).abstain = true := by
  simp [gate]

theorem conflict_veto (e : Evidence α) (a w : Bool) :
    (gate e a true w .conflict).abstain = true := rfl

theorem unknown_only_numeric (e : Evidence α) (a b w : Bool) :
    (gate e a b w .unknown).abstain = (a && w) := by
  cases b <;> rfl

/-- Combine a chain with the integrated gate. Even support cannot
    override a weak premise. This does not infer a posterior for goal. -/
theorem conditional_preservation {t : List (AxiomP (Fin n) (Fin m))}
    {root goal : Concept (Fin n) (Fin m)} {source out : Evidence α}
    {ι : Type} {I : Fin n → ι → Prop} {IR : Fin m → ι → ι → Prop}
    (h : Trace t root source goal out) (model : SatisfiesP I IR t) (weak : Bool) :
    (gate out true true weak .entailed).evidence = source ∧
    (gate out true true weak .entailed).abstain = weak ∧
    ∀ x, meaning I IR root x → meaning I IR goal x := by
  obtain ⟨same, sound⟩ := trace_sound h model
  exact ⟨same, by cases weak <;> rfl, sound⟩

/-- Preservation needs no model-existence assumption. -/
theorem trace_preserves {t : List (AxiomP (Fin n) (Fin m))}
    {root goal : Concept (Fin n) (Fin m)} {source out : Evidence α}
    (h : Trace t root source goal out) : out = source := by
  induction h with
  | premise => rfl
  | infer _ _ ih => exact ih

/-- The existing formal example supplies a nonempty trace. -/
theorem example_trace (e : Evidence α) :
    Trace snomedTBox (.atom 4) e (.ex 0 (.atom 3)) e :=
  .infer .premise check_subBPlusC_snomed_rg_organ

/-- Exact fixed-point margin test, for any common tick size. -/
def overlaps (cut p u : Nat) : Bool := decide (p ≤ cut + u ∧ cut ≤ p + u)

/-- Raising uncertainty cannot turn an abstention into an acceptance
    at fixed score and logical status under the integrated policy. -/
theorem uncertainty_monotone (cut id p u v : Nat) (s : Logical) (le : u ≤ v)
    (h : (gate ⟨id, p, u⟩ true true (overlaps cut p u) s).abstain = true) :
    (gate ⟨id, p, v⟩ true true (overlaps cut p v) s).abstain = true := by
  cases s <;> simp [gate, overlaps] at * <;> omega

end Sounio.ConditionalEvidence
