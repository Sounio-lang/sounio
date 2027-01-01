/-
  formal/SCGardenPromotionLattice.lean

  Pure-kernel Lean 4 formalization for Pillar XII:
  Garden Weather Radar & Anti-Overclaim Promotion Ledger
  (`docs/internal/garden/seeds/2026-05-09-above-the-stars.md`,
   `docs/internal/garden/seeds/2026-05-09-novelty-weather-map.md`,
   `docs/archived/GARDEN_ROSETTA.md`).

  Zero custom axioms, zero `sorry`, zero `native_decide`.
-/

namespace SCGardenPromotionLattice

inductive GardenStage where
  | garden
  | hypothesis
  | sounioExecutable
  | semanticsFrozen
  | parityOpen
  | claimReady
  deriving DecidableEq, Repr

def GardenStage.rank : GardenStage → Nat
  | .garden => 0
  | .hypothesis => 1
  | .sounioExecutable => 2
  | .semanticsFrozen => 3
  | .parityOpen => 4
  | .claimReady => 5

def stageOfRank : Nat → GardenStage
  | 0 => .garden
  | 1 => .hypothesis
  | 2 => .sounioExecutable
  | 3 => .semanticsFrozen
  | 4 => .parityOpen
  | _ => .claimReady

inductive SeedKind where
  | technical
  | protectedPhilosophy
  | clinicalTrajectory
  deriving DecidableEq, Repr

structure EvidenceFrame where
  currentVerified : GardenStage
  hasSounioExec : Bool
  hasFrozenHash : Bool
  parentHashMatches : Bool
  hasMaterialOrCppParity : Bool
  hasFalsifier : Bool
  actorIsLLM : Bool
  noClinicalAdviceBoundary : Bool
  deriving DecidableEq, Repr

def minStage (a b : GardenStage) : GardenStage :=
  if a.rank ≤ b.rank then a else b

def maxAdmissibleRank (k : SeedKind) (ev : EvidenceFrame) : Nat :=
  match k with
  | .protectedPhilosophy => 1
  | .clinicalTrajectory =>
    if !ev.noClinicalAdviceBoundary then 0
    else if !ev.hasSounioExec then 1
    else if !ev.hasFrozenHash || !ev.parentHashMatches then 2
    else if !ev.hasMaterialOrCppParity then 3
    else if !ev.hasFalsifier then 4
    else 5
  | .technical =>
    if !ev.hasSounioExec then 1
    else if !ev.hasFrozenHash || !ev.parentHashMatches then 2
    else if !ev.hasMaterialOrCppParity then 3
    else if !ev.hasFalsifier then 4
    else 5

def evaluateStage (k : SeedKind) (ev : EvidenceFrame) (requested : GardenStage) :
    GardenStage :=
  if ev.actorIsLLM then
    minStage requested ev.currentVerified
  else
    minStage requested (stageOfRank (maxAdmissibleRank k ev))

theorem protected_philosophy_never_leaves_garden_or_hypothesis
    (ev : EvidenceFrame) (req : GardenStage) (hNoLLM : ev.actorIsLLM = false) :
    (evaluateStage .protectedPhilosophy ev req).rank ≤ 1 := by
  unfold evaluateStage minStage maxAdmissibleRank stageOfRank
  simp [hNoLLM]
  cases req <;> decide

theorem clinical_trajectory_requires_no_advice_boundary
    (ev : EvidenceFrame) (req : GardenStage)
    (hNoLLM : ev.actorIsLLM = false)
    (hNoBound : ev.noClinicalAdviceBoundary = false) :
    evaluateStage .clinicalTrajectory ev req = .garden := by
  unfold evaluateStage minStage maxAdmissibleRank stageOfRank
  simp [hNoLLM, hNoBound]
  cases req <;> decide

theorem llm_review_only_cannot_promote
    (k : SeedKind) (ev : EvidenceFrame) (req : GardenStage)
    (hLLM : ev.actorIsLLM = true) :
    (evaluateStage k ev req).rank ≤ ev.currentVerified.rank := by
  unfold evaluateStage minStage
  simp [hLLM]
  cases req <;> cases ev.currentVerified <;> decide

theorem parent_hash_drift_demotes_below_frozen
    (k : SeedKind) (ev : EvidenceFrame) (req : GardenStage)
    (hNoLLM : ev.actorIsLLM = false)
    (hDrift : ev.parentHashMatches = false) :
    (evaluateStage k ev req).rank ≤ GardenStage.sounioExecutable.rank := by
  unfold evaluateStage minStage maxAdmissibleRank stageOfRank
  simp [hNoLLM, hDrift]
  cases k <;> cases ev.noClinicalAdviceBoundary <;> cases ev.hasSounioExec <;>
    cases req <;> decide

theorem claim_ready_iff_full_chain (k : SeedKind) (ev : EvidenceFrame) :
    evaluateStage k ev .claimReady = .claimReady ↔
      (if ev.actorIsLLM then
        ev.currentVerified = .claimReady
      else
        k ≠ .protectedPhilosophy ∧
        ev.hasSounioExec = true ∧
        ev.hasFrozenHash = true ∧
        ev.parentHashMatches = true ∧
        ev.hasMaterialOrCppParity = true ∧
        ev.hasFalsifier = true ∧
        (k = .clinicalTrajectory → ev.noClinicalAdviceBoundary = true)) := by
  cases ev with
  | mk cV hE hF hP hM hX hLLM hN =>
    cases hLLM <;> cases k <;> cases cV <;> cases hE <;> cases hF <;>
      cases hP <;> cases hM <;> cases hX <;> cases hN <;> decide

end SCGardenPromotionLattice
