/-
  formal/SCMetrologicalCompilationArena.lean

  Pure-kernel Lean 4 formalization for Pillar X:
  Hostile-Reviewer Metrological Compilation Arena
  (`docs/internal/garden/seeds/2026-05-09-novelty-weather-map.md`, Constellations 1 & 2).

  Zero custom axioms, zero `sorry`, zero `native_decide`.
-/

namespace SCMetrologicalCompilationArena

/-! ## 1. GUM 1st-order blindness at a stationary quadratic point `f(x) = (x - x₀)²` -/

def gum1VarAtStationary (_u : Nat) : Nat := 0
def secondOrderVarAtStationary (u : Nat) : Nat := 2 * u * u * u * u

theorem gum1_stationary_blindness (u : Nat) (hu : u > 0) :
    gum1VarAtStationary u = 0 ∧ secondOrderVarAtStationary u > 0 := by
  refine ⟨rfl, ?_⟩
  unfold secondOrderVarAtStationary
  have h1 : 2 * u > 0 := Nat.mul_pos (by decide) hu
  have h2 : 2 * u * u > 0 := Nat.mul_pos h1 hu
  have h3 : 2 * u * u * u > 0 := Nat.mul_pos h2 hu
  exact Nat.mul_pos h3 hu

/-! ## 2. Refinement-only intervals lose source identity (`X - X` vs `X₁ - X₂`) -/

def intervalSubHalfWidth (d : Nat) : Nat := 2 * d
def selfDiffTrueVar : Nat := 0
def independentDiffVar (u : Nat) : Nat := 2 * u * u

theorem refinement_only_loses_source_identity (d : Nat) (hd : d > 0) :
    intervalSubHalfWidth d = 2 * d ∧
    intervalSubHalfWidth d > 0 ∧
    selfDiffTrueVar = 0 := by
  refine ⟨rfl, ?_, rfl⟩
  unfold intervalSubHalfWidth
  exact Nat.mul_pos (by decide) hd

/-! ## 3. Uncertain<T>-style latent RNG seed aliasing collapses variance -/

def aliasedDiffVar : Nat := 0

theorem uncertain_seed_aliasing_collapses_variance (u : Nat) (hu : u > 0) :
    aliasedDiffVar = 0 ∧ independentDiffVar u > 0 := by
  refine ⟨rfl, ?_⟩
  unfold independentDiffVar
  exact Nat.mul_pos (Nat.mul_pos (by decide) hu) hu

/-! ## 4. Coupled renal + hepatic PBPK covariance omission flips safety gate -/

def varOmitted (cR cH uCal uR uH : Nat) : Nat :=
  cR * cR * (uCal * uCal + uR * uR) + cH * cH * (uCal * uCal + uH * uH)

def covTerm (cR cH uCal : Nat) : Nat :=
  2 * cR * cH * uCal * uCal

def varFull (cR cH uCal uR uH : Nat) : Nat :=
  varOmitted cR cH uCal uR uH + covTerm cR cH uCal

theorem pbpk_var_full_strictly_exceeds_omitted
    (cR cH uCal uR uH : Nat)
    (hR : cR > 0) (hH : cH > 0) (hU : uCal > 0) :
    varFull cR cH uCal uR uH > varOmitted cR cH uCal uR uH := by
  unfold varFull covTerm
  have h1 : 2 * cR > 0 := Nat.mul_pos (by decide) hR
  have h2 : 2 * cR * cH > 0 := Nat.mul_pos h1 hH
  have h3 : 2 * cR * cH * uCal > 0 := Nat.mul_pos h2 hU
  have h4 : 2 * cR * cH * uCal * uCal > 0 := Nat.mul_pos h3 hU
  exact Nat.lt_add_of_pos_right h4

theorem pbpk_covariance_omission_flips_safety_gate :
    let marginSq := 125 * 125
    varOmitted 3 4 20 10 10 = 12500 ∧
    covTerm 3 4 20 = 9600 ∧
    varFull 3 4 20 10 10 = 22100 ∧
    varOmitted 3 4 20 10 10 ≤ marginSq ∧
    varFull 3 4 20 10 10 > marginSq := by
  decide

/-! ## 5. Sounio typed collapse guard (no silent `Knowledge<T> -> T`) -/

def collapseToPlain (hasAuditGuard withinBudget : Bool) : Option Nat :=
  if hasAuditGuard && withinBudget then some 1 else none

theorem sounio_typed_collapse_gate_iff (hasAuditGuard withinBudget : Bool) :
    collapseToPlain hasAuditGuard withinBudget = some 1 ↔
      hasAuditGuard = true ∧ withinBudget = true := by
  cases hasAuditGuard <;> cases withinBudget <;> decide

end SCMetrologicalCompilationArena
