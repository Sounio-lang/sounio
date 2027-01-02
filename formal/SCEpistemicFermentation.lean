/-
  formal/SCEpistemicFermentation.lean

  Pure-kernel Lean 4 formalization for Pillar VII:
  Generic `PathKnowledge<T, P>` & Epistemic Fermentation
  (`docs/internal/garden/seeds/2026-05-10-epistemic-fermentation.md`).

  Zero custom axioms, zero `sorry`, zero `native_decide`.
-/

namespace SCEpistemicFermentation

/-! ## 1. Five-tier fermentation admissibility join-semilattice -/

inductive FermentPath where
  | directAssay
  | calibratedDerived
  | modelImputed
  | simulated
  | unknown
  deriving DecidableEq, Repr

def FermentPath.rank : FermentPath → Nat
  | .directAssay => 4
  | .calibratedDerived => 3
  | .modelImputed => 2
  | .simulated => 1
  | .unknown => 0

-- Conservative epistemic composition: combining two sources inherits the
-- weaker admissibility tier (no laundering of imputed/simulated data).
def FermentPath.join (a b : FermentPath) : FermentPath :=
  if a.rank ≤ b.rank then a else b

theorem join_comm (a b : FermentPath) : a.join b = b.join a := by
  cases a <;> cases b <;> decide

theorem join_assoc (a b c : FermentPath) :
    (a.join b).join c = a.join (b.join c) := by
  cases a <;> cases b <;> cases c <;> decide

theorem join_idem (a : FermentPath) : a.join a = a := by
  cases a <;> decide

theorem no_fermentation_upgrading (a b : FermentPath) :
    (a.join b).rank ≤ a.rank ∧ (a.join b).rank ≤ b.rank := by
  cases a <;> cases b <;> decide

/-! ## 2. Same surface ≠ same admissibility -/

structure PathRecord where
  val : Int
  uncBp : Nat
  path : FermentPath
  sealTag : Nat
  deriving DecidableEq, Repr

def admissibleForDirectAssay (r : PathRecord) : Bool :=
  r.path == .directAssay

theorem same_surface_distinct_admissibility :
    ∃ rDirect rImputed : PathRecord,
      rDirect.val = rImputed.val ∧
      rDirect.uncBp = rImputed.uncBp ∧
      rDirect.path ≠ rImputed.path ∧
      admissibleForDirectAssay rDirect = true ∧
      admissibleForDirectAssay rImputed = false := by
  refine ⟨
    { val := 0, uncBp := 500, path := .directAssay, sealTag := 1 },
    { val := 0, uncBp := 500, path := .modelImputed, sealTag := 2 },
    ?_
  ⟩
  decide

/-! ## 3. Explicit discharge soundness and completeness -/

structure DischargedPath where
  val : Int
  uncBp : Nat
  sourcePath : FermentPath
  reasonTag : Nat
  hReason : reasonTag ≠ 0

def dischargePath (r : PathRecord) (reasonTag : Nat) : Option DischargedPath :=
  if h : reasonTag = 0 then none
  else some { val := r.val
              uncBp := r.uncBp
              sourcePath := r.path
              reasonTag := reasonTag
              hReason := h }

theorem dischargePath_sound_complete (r : PathRecord) (reasonTag : Nat) :
    (dischargePath r reasonTag).isSome = true ↔ reasonTag ≠ 0 := by
  by_cases h : reasonTag = 0
  · simp [dischargePath, h]
  · simp [dischargePath, h]

theorem dischargePath_preserves_source (r : PathRecord) {reasonTag : Nat}
    (h : reasonTag ≠ 0) :
    ∃ d, dischargePath r reasonTag = some d ∧
         d.sourcePath = r.path ∧
         d.reasonTag = reasonTag ∧
         d.val = r.val ∧
         d.uncBp = r.uncBp := by
  refine ⟨{ val := r.val
            uncBp := r.uncBp
            sourcePath := r.path
            reasonTag := reasonTag
            hReason := h }, ?_, rfl, rfl, rfl, rfl⟩
  simp [dischargePath, h]

/-! ## 4. Seal verification boundary -/

def verifySeal (expected actual : Nat) : Bool :=
  expected == actual

theorem verifySeal_iff_eq (expected actual : Nat) :
    verifySeal expected actual = true ↔ actual = expected := by
  unfold verifySeal
  rw [beq_iff_eq]
  exact eq_comm

theorem tampered_seal_rejected {expected actual : Nat}
    (h : actual ≠ expected) :
    verifySeal expected actual = false := by
  unfold verifySeal
  exact beq_false_of_ne (Ne.symm h)

end SCEpistemicFermentation
