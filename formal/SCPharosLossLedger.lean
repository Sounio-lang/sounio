import Init.Data.List.Basic

/-!
  SCPharosLossLedger.lean — Pillar I (Year-2): Pharos Compiler Loss Semiring & Certificate
  (`0` custom axioms, `0` `sorry`, `0` `native_decide`)

  Mechanizes the bounded provenance-loss join-semilattice underlying the Pharos
  loss-ledger seed (`docs/internal/garden/seeds/2026-08-29-pharos-loss-ledger.md`):

    LossFree < RoundingShift < Reassociation < PrecisionDemotion(bits)
      < ProvenanceCollapse < UnaccountedSilence

  where `PrecisionDemotion b1` and `PrecisionDemotion b2` compose by taking
  `Nat.min b1 b2` (narrower mantissa strictly dominates wider mantissa; e.g.
  `f64 (53b) -> f32 (24b) -> f64 (53b)` never launders back to 53 bits).

  Headline theorems:
    1. `lossCompose_assoc`, `lossCompose_comm`, `lossCompose_idem`
    2. `lossCompose_lossFree_left`, `lossCompose_silence_left`, `lossCompose_silence_right`
    3. `precisionDemotion_dominance`
    4. `unaccounted_pass_refused`
    5. `max_loss_budget_sound_complete`
    6. `calibrated_crime_exact_localization`
-/

namespace Sounio.SCPharosLossLedger

/-- Compiler provenance/numerical loss grades ordered from exact preservation to
    absorbing unaccounted silence. -/
inductive LossGrade where
  | lossFree
  | roundingShift
  | reassociation
  | precisionDemotion (mantissaBits : Nat)
  | provenanceCollapse
  | unaccountedSilence
deriving DecidableEq, Repr

/-- Coarse severity rank (0..5). Within rank 3 (`precisionDemotion`), fewer
    mantissa bits means strictly greater precision loss. -/
def lossRank : LossGrade → Nat
  | .lossFree            => 0
  | .roundingShift       => 1
  | .reassociation       => 2
  | .precisionDemotion _ => 3
  | .provenanceCollapse  => 4
  | .unaccountedSilence  => 5

/-- Order relation `a ≤ b` meaning grade `b` is at least as lossy as grade `a`. -/
def lossLe (a b : LossGrade) : Prop :=
  match a, b with
  | .precisionDemotion ba, .precisionDemotion bb => bb ≤ ba
  | x, y => lossRank x ≤ lossRank y

instance (a b : LossGrade) : Decidable (lossLe a b) := by
  cases a <;> cases b <;> unfold lossLe lossRank <;> infer_instance

/-- Sequential pass composition (join in the bounded loss semilattice). -/
def lossCompose (a b : LossGrade) : LossGrade :=
  match a, b with
  | .unaccountedSilence, _ => .unaccountedSilence
  | _, .unaccountedSilence => .unaccountedSilence
  | .provenanceCollapse, _ => .provenanceCollapse
  | _, .provenanceCollapse => .provenanceCollapse
  | .precisionDemotion ba, .precisionDemotion bb => .precisionDemotion (Nat.min ba bb)
  | .precisionDemotion ba, _ => .precisionDemotion ba
  | _, .precisionDemotion bb => .precisionDemotion bb
  | .reassociation, _ => .reassociation
  | _, .reassociation => .reassociation
  | .roundingShift, _ => .roundingShift
  | _, .roundingShift => .roundingShift
  | .lossFree, .lossFree => .lossFree

theorem lossCompose_assoc (a b c : LossGrade) :
    lossCompose (lossCompose a b) c = lossCompose a (lossCompose b c) := by
  cases a <;> cases b <;> cases c <;> simp [lossCompose, Nat.min_assoc]

theorem lossCompose_comm (a b : LossGrade) :
    lossCompose a b = lossCompose b a := by
  cases a <;> cases b <;> simp [lossCompose, Nat.min_comm]

theorem lossCompose_idem (a : LossGrade) :
    lossCompose a a = a := by
  cases a <;> simp [lossCompose]

theorem lossCompose_lossFree_left (a : LossGrade) :
    lossCompose .lossFree a = a := by
  cases a <;> rfl

theorem lossCompose_lossFree_right (a : LossGrade) :
    lossCompose a .lossFree = a := by
  cases a <;> rfl

theorem lossCompose_silence_left (a : LossGrade) :
    lossCompose .unaccountedSilence a = .unaccountedSilence := by
  cases a <;> rfl

theorem lossCompose_silence_right (a : LossGrade) :
    lossCompose a .unaccountedSilence = .unaccountedSilence := by
  cases a <;> rfl

/-- Narrower mantissa demotion strictly dominates wider mantissa demotion.
    In particular, `f64 (53) -> f32 (24) -> f64 (53)` collapses to `24`. -/
theorem precisionDemotion_dominance (b1 b2 : Nat) :
    lossCompose (.precisionDemotion b1) (.precisionDemotion b2) =
      .precisionDemotion (Nat.min b1 b2) := rfl

theorem f64_f32_widening_does_not_launder :
    lossCompose (lossCompose (.precisionDemotion 53) (.precisionDemotion 24))
      (.precisionDemotion 53) = .precisionDemotion 24 := by
  rfl

theorem lossCompose_rank_ge_left (a b : LossGrade) :
    lossRank a ≤ lossRank (lossCompose a b) := by
  cases a <;> cases b <;> simp [lossCompose, lossRank]

theorem lossCompose_rank_ge_right (a b : LossGrade) :
    lossRank b ≤ lossRank (lossCompose a b) := by
  cases a <;> cases b <;> simp [lossCompose, lossRank]

theorem lossCompose_eq_silence_iff (a b : LossGrade) :
    lossCompose a b = .unaccountedSilence ↔
      a = .unaccountedSilence ∨ b = .unaccountedSilence := by
  cases a <;> cases b <;> simp [lossCompose]

/-! ## Closed-World Pass Registry & `--max-loss` Budget Enforcement -/

/-- Closed-world registry mapping pass IDs to their declared ceiling loss grade. -/
abbrev PassRegistry := Nat → Option LossGrade

structure PassStep where
  passId : Nat
  siteId : Nat
  observed : Option LossGrade
deriving DecidableEq, Repr

/-- Evaluate a single pass step against the closed-world registry.
    Any unregistered pass, missing witness, or loss exceeding the pass's
    declared ceiling immediately produces absorbing `.unaccountedSilence`. -/
def evalPass (reg : PassRegistry) (step : PassStep) : LossGrade :=
  match reg step.passId, step.observed with
  | some ceiling, some obs =>
      if lossLe obs ceiling then obs else .unaccountedSilence
  | _, _ => .unaccountedSilence

def evalTrace (reg : PassRegistry) : List PassStep → LossGrade
  | [] => .lossFree
  | s :: rest => lossCompose (evalPass reg s) (evalTrace reg rest)

theorem evalTrace_eq_silence_of_unregistered (reg : PassRegistry) (trace : List PassStep)
    (s : PassStep) (hmem : s ∈ trace) (hunreg : reg s.passId = none) :
    evalTrace reg trace = .unaccountedSilence := by
  induction trace with
  | nil => cases hmem
  | cons hd tl ih =>
    simp only [List.mem_cons] at hmem
    simp only [evalTrace]
    rcases hmem with rfl | htl
    · have hpass : evalPass reg s = .unaccountedSilence := by
        simp [evalPass, hunreg]
      rw [hpass, lossCompose_silence_left]
    · rw [ih htl, lossCompose_silence_right]

theorem evalTrace_no_unregistered_of_ne_silence (reg : PassRegistry) (trace : List PassStep)
    (hne : evalTrace reg trace ≠ .unaccountedSilence) :
    ∀ s ∈ trace, reg s.passId ≠ none := by
  intro s hmem hnone
  exact hne (evalTrace_eq_silence_of_unregistered reg trace s hmem hnone)

inductive BudgetVerdict where
  | admitted (total : LossGrade)
  | refusedSilence
  | refusedBudget (siteIndex : Nat) (grade : LossGrade)
deriving DecidableEq, Repr

def firstExceeding (reg : PassRegistry) (budget : LossGrade) : Nat → List PassStep → Option (Nat × LossGrade)
  | _, [] => none
  | idx, s :: rest =>
      let g := evalPass reg s
      if lossLe g budget then firstExceeding reg budget (idx + 1) rest
      else some (idx, g)

def checkMaxLoss (reg : PassRegistry) (budget : LossGrade) (trace : List PassStep) : BudgetVerdict :=
  if lossRank budget ≥ 5 then
    .refusedSilence
  else
    let total := evalTrace reg trace
    if total == .unaccountedSilence then
      .refusedSilence
    else if lossLe total budget then
      .admitted total
    else
      match firstExceeding reg budget 0 trace with
      | some (idx, g) => .refusedBudget idx g
      | none => .refusedSilence

/-- Any unregistered pass in a trace forces `.refusedSilence` for every budget. -/
theorem unaccounted_pass_refused (reg : PassRegistry) (budget : LossGrade)
    (trace : List PassStep) (s : PassStep) (hmem : s ∈ trace) (hunreg : reg s.passId = none) :
    checkMaxLoss reg budget trace = .refusedSilence := by
  unfold checkMaxLoss
  split
  · rfl
  · have hsil := evalTrace_eq_silence_of_unregistered reg trace s hmem hunreg
    simp [hsil]

/-- Soundness and completeness of `--max-loss` budget enforcement. -/
theorem max_loss_budget_sound_complete (reg : PassRegistry) (budget : LossGrade)
    (trace : List PassStep) (total : LossGrade) :
    checkMaxLoss reg budget trace = .admitted total ↔
      lossRank budget < 5 ∧
      total = evalTrace reg trace ∧
      total ≠ .unaccountedSilence ∧
      lossLe total budget ∧
      (∀ s ∈ trace, reg s.passId ≠ none) := by
  constructor
  · intro h
    unfold checkMaxLoss at h
    split at h
    · cases h
    · rename_i hbud
      dsimp only at h
      split at h
      · cases h
      · rename_i hns
        have hne : evalTrace reg trace ≠ .unaccountedSilence := by
          intro heq
          apply hns
          simp [heq]
        split at h
        · rename_i hle
          injection h with ht
          subst ht
          exact ⟨Nat.lt_of_not_ge hbud, rfl, hne, hle,
            evalTrace_no_unregistered_of_ne_silence reg trace hne⟩
        · cases hfe : firstExceeding reg budget 0 trace with
          | none => rw [hfe] at h; cases h
          | some p => rw [hfe] at h; cases h
  · rintro ⟨hbud, rfl, hne, hle, _⟩
    unfold checkMaxLoss
    have hnotge : ¬ lossRank budget ≥ 5 := Nat.not_le.mpr hbud
    have hbeq : (evalTrace reg trace == .unaccountedSilence) = false := by
      cases heq : evalTrace reg trace == .unaccountedSilence with
      | false => rfl
      | true =>
        exact absurd (eq_of_beq heq) hne
    simp [hnotge, hbeq, hle]

/-! ## Calibrated Crime Exact Localization -/

def diffStep (reg : PassRegistry) (clean planted : PassStep) : Option LossGrade :=
  let gc := evalPass reg clean
  let gp := evalPass reg planted
  if gc == gp then none else some gp

def diffTrace (reg : PassRegistry) : List PassStep → List PassStep → List (Option LossGrade)
  | [], [] => []
  | c :: cs, p :: ps => diffStep reg c p :: diffTrace reg cs ps
  | _, _ => []

/-- If a trace matches the clean baseline everywhere except index `k`, where one
    `.reassociation` rewrite is planted, then `diffTrace` flags index `k` with
    `some .reassociation` and emits `none` at every other index `j ≠ k`. -/
theorem calibrated_crime_exact_localization
    (reg : PassRegistry)
    (prefixSteps suffixSteps : List PassStep)
    (cleanAtK plantedAtK : PassStep)
    (hclean : evalPass reg cleanAtK = .lossFree)
    (hplanted : evalPass reg plantedAtK = .reassociation) :
    let cleanTrace := prefixSteps ++ [cleanAtK] ++ suffixSteps
    let plantedTrace := prefixSteps ++ [plantedAtK] ++ suffixSteps
    let diffs := diffTrace reg cleanTrace plantedTrace
    diffs.length = prefixSteps.length + 1 + suffixSteps.length ∧
    diffs[prefixSteps.length]? = some (some .reassociation) ∧
    (∀ j, j < diffs.length → j ≠ prefixSteps.length → diffs[j]? = some none) := by
  have hdiff_self : ∀ xs : List PassStep,
      diffTrace reg xs xs = xs.map (fun _ => none) := by
    intro xs
    induction xs with
    | nil => rfl
    | cons x rest ih =>
      simp [diffTrace, diffStep, ih]
  have hdiff_append : ∀ a1 a2 b1 b2 : List PassStep,
      a1.length = b1.length →
      diffTrace reg (a1 ++ a2) (b1 ++ b2) =
        diffTrace reg a1 b1 ++ diffTrace reg a2 b2 := by
    intro a1
    induction a1 with
    | nil =>
      intro a2 b1 b2 hlen
      cases b1 with
      | nil => rfl
      | cons _ _ => cases hlen
    | cons x xs ih =>
      intro a2 b1 b2 hlen
      cases b1 with
      | nil => cases hlen
      | cons y ys =>
        simp only [List.length_cons, Nat.succ.injEq] at hlen
        simp only [List.cons_append, diffTrace]
        rw [ih a2 ys b2 hlen]
  dsimp only
  rw [List.append_assoc, List.append_assoc]
  rw [hdiff_append prefixSteps _ prefixSteps _ rfl]
  rw [hdiff_self prefixSteps]
  have hmid : diffTrace reg ([cleanAtK] ++ suffixSteps) ([plantedAtK] ++ suffixSteps) =
      some .reassociation :: suffixSteps.map (fun _ => none) := by
    simp only [List.singleton_append, diffTrace, diffStep, hclean, hplanted]
    rw [hdiff_self suffixSteps]
    rfl
  rw [hmid]
  refine ⟨?_, ?_, ?_⟩
  · simp; omega
  · simp
  · intro j hlt hne
    by_cases hjp : j < prefixSteps.length
    · rw [List.getElem?_append_left (by simp [hjp])]
      simp [hjp]
    · have hge : prefixSteps.length ≤ j := Nat.le_of_not_lt hjp
      have hidx : j - prefixSteps.length = (j - prefixSteps.length - 1) + 1 := by omega
      rw [List.getElem?_append_right (by rw [List.length_map]; exact hge)]
      rw [List.length_map, hidx, List.getElem?_cons_succ]
      simp only [List.length_append, List.length_map, List.length_cons] at hlt
      have hsuf : j - prefixSteps.length - 1 < suffixSteps.length := by omega
      simp [hsuf]

/-- Concrete witness: a single planted `.reassociation` in a clean 3-step trace
    is refused under `--max-loss=rounding-shift` at exact index `1`. -/
theorem calibrated_crime_refused_at_index_1 :
    let reg : PassRegistry := fun id =>
      if id = 0 then some .lossFree
      else if id = 1 then some .reassociation
      else none
    let planted : List PassStep := [
      ⟨0, 10, some .lossFree⟩,
      ⟨1, 20, some .reassociation⟩,
      ⟨0, 30, some .lossFree⟩
    ]
    checkMaxLoss reg .roundingShift planted = .refusedBudget 1 .reassociation := by
  decide

end Sounio.SCPharosLossLedger
