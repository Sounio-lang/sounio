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
    7. `verdict_basis_is_weakest`, `census_is_not_event`, `silence_never_admitted`
       (Pharos Live: stage records, their basis, and the verdict line of the
       ledger the compiler writes; see the last section)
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

/-! ## Stage records, basis, and the verdict line (Pharos Live, ledger schema 2)

  The compiler's ledger carries one record per stage of the route (`100 frontend`,
  `110 lowering`, `120 optimizer`, `130 codegen`). Each record states on what
  basis its grade rests:

    * `event`  — the stage is instrumented; the grade is composed from what the
                 stage reported in this compilation;
    * `census` — the stage is not instrumented; a stated static search found no
                 lossy transformation in it;
    * `none`   — neither. Such a stage counts as `unaccountedSilence` whatever
                 grade is written next to it.

  The verdict line carries the composition of the stage grades and the weakest
  basis among the stages (`none < census < event`). This section models exactly
  that rule and the three outcomes of `pharos_ledger verify-ledger` that depend
  on it (exit 0 admitted, 1 over budget, 2 silence). It does not model the file
  syntax, the pass-id table, or the ELF digest; those are checked by the two
  executables only. -/

/-- On what a stage's grade rests. -/
inductive Basis where
  | none
  | census
  | event
deriving DecidableEq, Repr

/-- `none < census < event`. -/
def basisRank : Basis → Nat
  | .none   => 0
  | .census => 1
  | .event  => 2

/-- `a ≤ b`: basis `a` is at most as strong as basis `b`. -/
def basisLe (a b : Basis) : Prop := basisRank a ≤ basisRank b

instance (a b : Basis) : Decidable (basisLe a b) := by
  unfold basisLe; infer_instance

/-- The weaker of two bases (meet in `none < census < event`). -/
def weakest (a b : Basis) : Basis :=
  if basisRank a ≤ basisRank b then a else b

theorem basisLe_refl (a : Basis) : basisLe a a := Nat.le_refl _

theorem basisLe_trans {a b c : Basis} (hab : basisLe a b) (hbc : basisLe b c) :
    basisLe a c := Nat.le_trans hab hbc

theorem weakest_le_left (a b : Basis) : basisLe (weakest a b) a := by
  cases a <;> cases b <;> decide

theorem weakest_le_right (a b : Basis) : basisLe (weakest a b) b := by
  cases a <;> cases b <;> decide

theorem weakest_eq_or (a b : Basis) : weakest a b = a ∨ weakest a b = b := by
  cases a <;> cases b <;> decide

theorem weakest_comm (a b : Basis) : weakest a b = weakest b a := by
  cases a <;> cases b <;> rfl

theorem weakest_assoc (a b c : Basis) :
    weakest (weakest a b) c = weakest a (weakest b c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem weakest_event_right (a : Basis) : weakest a .event = a := by
  cases a <;> rfl

theorem weakest_eq_event_iff (a b : Basis) :
    weakest a b = .event ↔ a = .event ∧ b = .event := by
  cases a <;> cases b <;> decide

theorem weakest_eq_none_iff (a b : Basis) :
    weakest a b = .none ↔ a = .none ∨ b = .none := by
  cases a <;> cases b <;> decide

/-- One `stage` line of the ledger. -/
structure StageRecord where
  stageId : Nat
  basis : Basis
  grade : LossGrade
deriving DecidableEq, Repr

/-- The grade a stage contributes: a stage with basis `none` is not measured,
    so it contributes `unaccountedSilence` whatever grade it carries. -/
def stageGrade (s : StageRecord) : LossGrade :=
  match s.basis with
  | .none => .unaccountedSilence
  | _ => s.grade

/-- Composition of the stage grades, starting from `lossFree`. -/
def verdictGrade : List StageRecord → LossGrade
  | [] => .lossFree
  | s :: rest => lossCompose (stageGrade s) (verdictGrade rest)

/-- Weakest basis of a list, starting from the strongest (`event`). -/
def weakestOf : List StageRecord → Basis
  | [] => .event
  | s :: rest => weakest s.basis (weakestOf rest)

/-- Basis of the verdict line: the weakest basis among the stages. A ledger
    with no stage record has measured nothing, so its basis is `none`
    (`ll_weakest_basis` in `self-hosted/ir/loss_ledger.sio` returns `0` there). -/
def verdictBasis : List StageRecord → Basis
  | [] => .none
  | s :: rest => weakestOf (s :: rest)

/-- The verdict line: composed grade and weakest basis. -/
structure Verdict where
  grade : LossGrade
  basis : Basis
deriving DecidableEq, Repr

def verdict (stages : List StageRecord) : Verdict :=
  ⟨verdictGrade stages, verdictBasis stages⟩

theorem weakestOf_le (stages : List StageRecord) :
    ∀ s ∈ stages, basisLe (weakestOf stages) s.basis := by
  induction stages with
  | nil => intro s hs; cases hs
  | cons hd tl ih =>
    intro s hs
    simp only [List.mem_cons] at hs
    simp only [weakestOf]
    rcases hs with rfl | htl
    · exact weakest_le_left _ _
    · exact basisLe_trans (weakest_le_right _ _) (ih s htl)

theorem weakestOf_attained (stages : List StageRecord) (hne : stages ≠ []) :
    ∃ s ∈ stages, s.basis = weakestOf stages := by
  induction stages with
  | nil => exact absurd rfl hne
  | cons hd tl ih =>
    cases tl with
    | nil =>
      exact ⟨hd, List.mem_cons_self, by simp [weakestOf, weakest_event_right]⟩
    | cons hd2 tl2 =>
      have ih' := ih (by simp)
      rcases ih' with ⟨s, hs, hseq⟩
      rcases weakest_eq_or hd.basis (weakestOf (hd2 :: tl2)) with h | h
      · exact ⟨hd, List.mem_cons_self, by simp only [weakestOf] at h ⊢; exact h.symm⟩
      · refine ⟨s, List.mem_cons_of_mem _ hs, ?_⟩
        simp only [weakestOf] at h hseq ⊢
        rw [h]; exact hseq

theorem verdictBasis_eq_weakestOf (stages : List StageRecord) (hne : stages ≠ []) :
    verdictBasis stages = weakestOf stages := by
  cases stages with
  | nil => exact absurd rfl hne
  | cons _ _ => rfl

/-- **The basis on the verdict line is the weakest basis among the stages.**
    It is a lower bound of every stage's basis; when there is at least one stage
    it is the basis of one of them; and with no stage at all it is `none`. -/
theorem verdict_basis_is_weakest (stages : List StageRecord) :
    (∀ s ∈ stages, basisLe (verdict stages).basis s.basis) ∧
    (stages ≠ [] → ∃ s ∈ stages, s.basis = (verdict stages).basis) ∧
    (stages = [] → (verdict stages).basis = .none) := by
  refine ⟨?_, ?_, ?_⟩
  · cases stages with
    | nil => intro s hs; cases hs
    | cons hd tl => exact weakestOf_le (hd :: tl)
  · intro hne
    have h := weakestOf_attained stages hne
    rw [← verdictBasis_eq_weakestOf stages hne] at h
    exact h
  · rintro rfl; rfl

/-- **A census is not a measurement.** If any stage rests on a census, or on
    nothing, the verdict's basis is not `event`. -/
theorem census_is_not_event (stages : List StageRecord)
    (h : ∃ s ∈ stages, s.basis = .census ∨ s.basis = .none) :
    (verdict stages).basis ≠ .event := by
  rcases h with ⟨s, hs, hb⟩
  have hle : basisLe (verdict stages).basis s.basis :=
    (verdict_basis_is_weakest stages).1 s hs
  intro heq
  rw [heq] at hle
  rcases hb with hb | hb <;> rw [hb] at hle <;> exact absurd hle (by decide)

/-- The converse reading: the verdict's basis is `event` exactly when there is
    at least one stage and every stage has basis `event`. -/
theorem verdict_basis_event_iff (stages : List StageRecord) :
    (verdict stages).basis = .event ↔
      stages ≠ [] ∧ ∀ s ∈ stages, s.basis = .event := by
  constructor
  · intro h
    have hne : stages ≠ [] := by
      rintro rfl
      exact absurd h (by decide)
    refine ⟨hne, fun s hs => ?_⟩
    have hle : basisLe (verdict stages).basis s.basis :=
      (verdict_basis_is_weakest stages).1 s hs
    rw [h] at hle
    cases hb : s.basis with
    | event => rfl
    | none => rw [hb] at hle; exact absurd hle (by decide)
    | census => rw [hb] at hle; exact absurd hle (by decide)
  · rintro ⟨hne, hall⟩
    rcases (verdict_basis_is_weakest stages).2.1 hne with ⟨s, hs, hseq⟩
    rw [← hseq]; exact hall s hs

theorem verdictGrade_silence_of_mem (stages : List StageRecord) (s : StageRecord)
    (hs : s ∈ stages) (hg : stageGrade s = .unaccountedSilence) :
    verdictGrade stages = .unaccountedSilence := by
  induction stages with
  | nil => cases hs
  | cons hd tl ih =>
    simp only [List.mem_cons] at hs
    simp only [verdictGrade]
    rcases hs with rfl | htl
    · rw [hg, lossCompose_silence_left]
    · rw [ih htl, lossCompose_silence_right]

/-- A stage with basis `none` makes the composed grade `unaccountedSilence`. -/
theorem none_basis_stage_is_silence (stages : List StageRecord) (s : StageRecord)
    (hs : s ∈ stages) (hb : s.basis = .none) :
    (verdict stages).grade = .unaccountedSilence :=
  verdictGrade_silence_of_mem stages s hs (by simp [stageGrade, hb])

/-- Outcome of checking a well-formed ledger, as the executables report it:
    exit 0, exit 1, exit 2. (Exit 3, malformed or digest mismatch, is outside
    this model.) -/
inductive LedgerOutcome where
  | admitted (v : Verdict)
  | overBudget (v : Verdict)
  | silence
deriving DecidableEq, Repr

/-- Silence is decided first and does not look at the budget; then the budget,
    if one is given. -/
def checkLedger (budget : Option LossGrade) (stages : List StageRecord) : LedgerOutcome :=
  let v := verdict stages
  if v.grade = .unaccountedSilence ∨ v.basis = .none then
    .silence
  else
    match budget with
    | none => .admitted v
    | some b => if lossLe v.grade b then .admitted v else .overBudget v

/-- **Silence is never admitted**, under any budget or none: an admitted
    verdict is the recomputed one, its grade is not `unaccountedSilence`, its
    basis is not `none`, and it is within the budget when there is one. -/
theorem silence_never_admitted (budget : Option LossGrade) (stages : List StageRecord)
    (v : Verdict) (h : checkLedger budget stages = .admitted v) :
    v = verdict stages ∧
    v.grade ≠ .unaccountedSilence ∧
    v.basis ≠ .none ∧
    (∀ b, budget = some b → lossLe v.grade b) := by
  unfold checkLedger at h
  dsimp only at h
  split at h
  · cases h
  · rename_i hns
    have hg : (verdict stages).grade ≠ .unaccountedSilence := fun e => hns (Or.inl e)
    have hb : (verdict stages).basis ≠ .none := fun e => hns (Or.inr e)
    cases budget with
    | none =>
      simp only at h
      injection h with hv
      subst hv
      exact ⟨rfl, hg, hb, fun b hbud => by cases hbud⟩
    | some b =>
      simp only at h
      split at h
      · rename_i hle
        injection h with hv
        subst hv
        refine ⟨rfl, hg, hb, fun b' hbud => ?_⟩
        injection hbud with hbb
        subst hbb
        exact hle
      · cases h

/-- Concrete witness, the shape of a ledger built without `-O`: three stages on
    a census basis, all `lossFree`. Admitted, and the basis is `census`, not
    `event`. -/
theorem no_optimizer_ledger_is_census :
    checkLedger none [⟨100, .census, .lossFree⟩, ⟨110, .census, .lossFree⟩,
                      ⟨130, .census, .lossFree⟩] =
      .admitted ⟨.lossFree, .census⟩ := by
  decide

/-- Concrete witness: one stage with basis `none` is silence even when the
    grade written next to it says `lossFree`, and even with no budget. -/
theorem none_basis_ledger_is_silence :
    checkLedger none [⟨100, .census, .lossFree⟩, ⟨110, .none, .lossFree⟩,
                      ⟨130, .census, .lossFree⟩] = .silence := by
  decide

end Sounio.SCPharosLossLedger
