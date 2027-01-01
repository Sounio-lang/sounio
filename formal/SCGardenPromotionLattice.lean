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
  let ceiling := stageOfRank (maxAdmissibleRank k ev)
  let capped := if ev.actorIsLLM then minStage ceiling ev.currentVerified else ceiling
  minStage requested capped

private theorem minStage_rank_le_left (a b : GardenStage) :
    (minStage a b).rank ≤ a.rank := by
  unfold minStage
  cases a <;> cases b <;> decide

private theorem minStage_rank_le_right (a b : GardenStage) :
    (minStage a b).rank ≤ b.rank := by
  unfold minStage
  cases a <;> cases b <;> decide

private theorem minStage_eq_garden_of_right (a : GardenStage) :
    minStage a .garden = .garden := by
  unfold minStage
  cases a <;> decide

private theorem minStage_eq_claimReady_iff (a b : GardenStage) :
    minStage a b = .claimReady ↔ a = .claimReady ∧ b = .claimReady := by
  unfold minStage
  cases a <;> cases b <;> decide

theorem protected_philosophy_never_leaves_garden_or_hypothesis
    (ev : EvidenceFrame) (req : GardenStage) :
    (evaluateStage .protectedPhilosophy ev req).rank ≤ 1 := by
  unfold evaluateStage
  cases ev.actorIsLLM
  · exact Nat.le_trans (minStage_rank_le_right _ _)
      (by simp [maxAdmissibleRank, stageOfRank, GardenStage.rank])
  · exact Nat.le_trans (minStage_rank_le_right _ _)
      (Nat.le_trans (minStage_rank_le_left _ _)
        (by simp [maxAdmissibleRank, stageOfRank, GardenStage.rank]))

theorem clinical_trajectory_requires_no_advice_boundary
    (ev : EvidenceFrame) (req : GardenStage)
    (hNoBound : ev.noClinicalAdviceBoundary = false) :
    evaluateStage .clinicalTrajectory ev req = .garden := by
  unfold evaluateStage maxAdmissibleRank stageOfRank
  simp [hNoBound]
  cases ev.actorIsLLM
  · exact minStage_eq_garden_of_right req
  · have hcap : minStage .garden ev.currentVerified = .garden := by
      unfold minStage; cases ev.currentVerified <;> decide
    simpa [hcap] using minStage_eq_garden_of_right req

theorem llm_review_only_cannot_promote
    (k : SeedKind) (ev : EvidenceFrame) (req : GardenStage)
    (hLLM : ev.actorIsLLM = true) :
    (evaluateStage k ev req).rank ≤ ev.currentVerified.rank := by
  unfold evaluateStage
  simp [hLLM]
  exact Nat.le_trans (minStage_rank_le_right _ _) (minStage_rank_le_right _ _)

theorem llm_review_respects_admissible_ceiling
    (k : SeedKind) (ev : EvidenceFrame) (req : GardenStage)
    (hLLM : ev.actorIsLLM = true) :
    (evaluateStage k ev req).rank ≤ (stageOfRank (maxAdmissibleRank k ev)).rank := by
  unfold evaluateStage
  simp [hLLM]
  exact Nat.le_trans (minStage_rank_le_right _ _) (minStage_rank_le_left _ _)

theorem parent_hash_drift_demotes_below_frozen
    (k : SeedKind) (ev : EvidenceFrame) (req : GardenStage)
    (hDrift : ev.parentHashMatches = false) :
    (evaluateStage k ev req).rank ≤ GardenStage.sounioExecutable.rank := by
  have hceil : (stageOfRank (maxAdmissibleRank k ev)).rank ≤ GardenStage.sounioExecutable.rank := by
    unfold maxAdmissibleRank stageOfRank
    simp [hDrift]
    cases k <;> cases ev.noClinicalAdviceBoundary <;> cases ev.hasSounioExec <;> decide
  unfold evaluateStage
  cases ev.actorIsLLM
  · exact Nat.le_trans (minStage_rank_le_right _ _) hceil
  · exact Nat.le_trans (minStage_rank_le_right _ _)
      (Nat.le_trans (minStage_rank_le_left _ _) hceil)

theorem claim_ready_iff_full_chain (k : SeedKind) (ev : EvidenceFrame) :
    evaluateStage k ev .claimReady = .claimReady ↔
      (k ≠ .protectedPhilosophy ∧
       ev.hasSounioExec = true ∧
       ev.hasFrozenHash = true ∧
       ev.parentHashMatches = true ∧
       ev.hasMaterialOrCppParity = true ∧
       ev.hasFalsifier = true ∧
       (k = .clinicalTrajectory → ev.noClinicalAdviceBoundary = true) ∧
       (ev.actorIsLLM = true → ev.currentVerified = .claimReady)) := by
  cases ev with
  | mk cV hE hF hP hM hX hLLM hN =>
    unfold evaluateStage
    rw [minStage_eq_claimReady_iff]
    cases hLLM
    · simp only [Bool.false_eq_true, ↓reduceIte, false_implies, and_true, true_and]
      cases k <;> cases hE <;> cases hF <;> cases hP <;> cases hM <;> cases hX <;> cases hN <;>
        simp [maxAdmissibleRank, stageOfRank]
    · simp only [↓reduceIte, forall_const, true_and]
      rw [minStage_eq_claimReady_iff]
      cases k <;> cases cV <;> cases hE <;> cases hF <;> cases hP <;> cases hM <;> cases hX <;> cases hN <;>
        simp [maxAdmissibleRank, stageOfRank]

end SCGardenPromotionLattice
