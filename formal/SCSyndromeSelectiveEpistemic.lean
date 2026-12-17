import Init.Data.Rat
import SCEpistemicSiliconTriad

/-!
  SCSyndromeSelectiveEpistemic.lean — ADR-053 Pure-Kernel Lean 4 Mechanization
  (`0` axioms, `0` sorry, `0` `native_decide`)

  Unifies Selective Epistemic Conditioning (`α`), Spatial Shard Reduction (`γ`),
  and Hardware TMR Fault Syndromes (`Silício`, `E421..E424`):

    1. Pillar γ (`syndrome_join_assoc_comm_idem`, `merge_syndrome_homomorphism`):
       Bounded join-semilattice `(Clean < CorrectedSEU < SplitBrain)` with 3-lane
       fault mask `Mask3` and disagree-limb counter. Parallel `Kulisch136` shard
       merging (`mergeShard`) is a homomorphism onto `(val136, syndromeJoin)`,
       conserving exact arithmetic and hardware fault provenance across arbitrary
       SLR/GPU reduction trees.
    2. Pillar α (`seu_selection_shifts_zero_mean_error`,
       `syndrome_conditioning_enclosure_sound`):
       Explicit 4-state regime-coupled SEU witness where unconditional error mean
       is `0`, while drops-SEU post-selection (`status == 0`) biases the conditional
       mean to `-1/3 ≠ 0` (and narrow unconditioned CIs exclude `0`).
       `condition_on_hardware_syndrome` restores exact unbiased stratum-weighted
       expectation (`0`) and conservative certified enclosure enclosing all
       realized errors and the true parameter `0`.
    3. Operational Type Soundness (`e421_e424_type_soundness`):
       Every program accepted by the `E421..E424` contract enforces syndrome
       conditioning on silicon provenance, forbids `status == 0` censoring bias,
       preserves fail-closed `RefusedHardwareSplitBrain` on `status == 2`, and
       enforces homomorphic `syndrome_join` on spatial shard merges.
-/

namespace Sounio.SCSyndromeSelectiveEpistemic

open Sounio.SCEpistemicSiliconTriad

/-! ## Pillar γ: Hardware Syndrome Lattice & Spatial Merge Homomorphism -/

inductive SyndromeStatus where
  | clean
  | correctedSEU
  | splitBrain
deriving DecidableEq, Repr

def statusRank : SyndromeStatus → Nat
  | .clean        => 0
  | .correctedSEU => 1
  | .splitBrain   => 2

def statusJoin (a b : SyndromeStatus) : SyndromeStatus :=
  match a, b with
  | .splitBrain, _ => .splitBrain
  | _, .splitBrain => .splitBrain
  | .correctedSEU, _ => .correctedSEU
  | _, .correctedSEU => .correctedSEU
  | .clean, .clean => .clean

structure SyndromeVote where
  status : SyndromeStatus
  laneMask : Mask3
  disagreeLimbs : Nat
deriving DecidableEq, Repr

def syndromeJoin (a b : SyndromeVote) : SyndromeVote :=
  { status := statusJoin a.status b.status
    laneMask := mask3Or a.laneMask b.laneMask
    disagreeLimbs := Nat.max a.disagreeLimbs b.disagreeLimbs }

private theorem statusJoin_assoc (a b c : SyndromeStatus) :
    statusJoin (statusJoin a b) c = statusJoin a (statusJoin b c) := by
  cases a <;> cases b <;> cases c <;> rfl

private theorem statusJoin_comm (a b : SyndromeStatus) :
    statusJoin a b = statusJoin b a := by
  cases a <;> cases b <;> rfl

private theorem statusJoin_idem (a : SyndromeStatus) :
    statusJoin a a = a := by
  cases a <;> rfl

private theorem mask3Or_assoc (a b c : Mask3) :
    mask3Or (mask3Or a b) c = mask3Or a (mask3Or b c) := by
  rcases a with ⟨a0, a1, a2⟩
  rcases b with ⟨b0, b1, b2⟩
  rcases c with ⟨c0, c1, c2⟩
  cases a0 <;> cases a1 <;> cases a2 <;>
  cases b0 <;> cases b1 <;> cases b2 <;>
  cases c0 <;> cases c1 <;> cases c2 <;> rfl

private theorem mask3Or_comm (a b : Mask3) :
    mask3Or a b = mask3Or b a := by
  rcases a with ⟨a0, a1, a2⟩
  rcases b with ⟨b0, b1, b2⟩
  cases a0 <;> cases a1 <;> cases a2 <;>
  cases b0 <;> cases b1 <;> cases b2 <;> rfl

private theorem mask3Or_idem (a : Mask3) :
    mask3Or a a = a := by
  rcases a with ⟨a0, a1, a2⟩
  cases a0 <;> cases a1 <;> cases a2 <;> rfl

private theorem nat_max_assoc (a b c : Nat) :
    Nat.max (Nat.max a b) c = Nat.max a (Nat.max b c) := by
  simp only [Nat.max_def]
  repeat' split
  all_goals omega

private theorem nat_max_comm (a b : Nat) :
    Nat.max a b = Nat.max b a := by
  simp only [Nat.max_def]
  repeat' split
  all_goals omega

private theorem nat_max_self (a : Nat) :
    Nat.max a a = a := by
  simp only [Nat.max_def]
  repeat' split
  all_goals omega

theorem syndrome_join_assoc_comm_idem (a b c : SyndromeVote) :
    syndromeJoin (syndromeJoin a b) c = syndromeJoin a (syndromeJoin b c) ∧
    syndromeJoin a b = syndromeJoin b a ∧
    syndromeJoin a a = a := by
  refine ⟨?_, ?_, ?_⟩
  · cases a; cases b; cases c
    simp only [syndromeJoin, statusJoin_assoc, mask3Or_assoc, nat_max_assoc]
  · cases a; cases b
    simp only [syndromeJoin, statusJoin_comm, mask3Or_comm, nat_max_comm]
  · cases a
    simp only [syndromeJoin, statusJoin_idem, mask3Or_idem, nat_max_self]

theorem syndrome_join_clean_iff (a b : SyndromeVote) :
    (syndromeJoin a b).status = .clean ↔ a.status = .clean ∧ b.status = .clean := by
  cases ha : a.status <;> cases hb : b.status <;> simp [syndromeJoin, statusJoin, ha, hb]

theorem syndrome_join_split_brain_monotone (a b : SyndromeVote)
    (h : a.status = .splitBrain ∨ b.status = .splitBrain) :
    (syndromeJoin a b).status = .splitBrain := by
  rcases h with ha | hb <;> cases h1 : a.status <;> cases h2 : b.status <;>
    simp_all [syndromeJoin, statusJoin]

structure SiliconShard where
  acc : Kulisch136
  syn : SyndromeVote

def mergeShard (s1 s2 : SiliconShard) : SiliconShard :=
  { acc := merge136 s1.acc s2.acc
    syn := syndromeJoin s1.syn s2.syn }

theorem merge_syndrome_homomorphism (s1 s2 s3 : SiliconShard) :
    val136 (mergeShard s1 s2).acc = val136 s1.acc + val136 s2.acc ∧
    (mergeShard s1 s2).syn = syndromeJoin s1.syn s2.syn ∧
    val136 (mergeShard s1 s2).acc = val136 (mergeShard s2 s1).acc ∧
    (mergeShard s1 s2).syn = (mergeShard s2 s1).syn ∧
    val136 (mergeShard (mergeShard s1 s2) s3).acc =
      val136 (mergeShard s1 (mergeShard s2 s3)).acc ∧
    (mergeShard (mergeShard s1 s2) s3).syn =
      (mergeShard s1 (mergeShard s2 s3)).syn := by
  have h12 : val136 (mergeShard s1 s2).acc = val136 s1.acc + val136 s2.acc := by
    simp only [mergeShard]
    exact val136_merge_hom s1.acc s2.acc
  have h21 : val136 (mergeShard s2 s1).acc = val136 s2.acc + val136 s1.acc := by
    simp only [mergeShard]
    exact val136_merge_hom s2.acc s1.acc
  have h12_3 : val136 (mergeShard (mergeShard s1 s2) s3).acc =
      val136 s1.acc + val136 s2.acc + val136 s3.acc := by
    simp only [mergeShard, val136_merge_hom]
  have h1_23 : val136 (mergeShard s1 (mergeShard s2 s3)).acc =
      val136 s1.acc + (val136 s2.acc + val136 s3.acc) := by
    simp only [mergeShard, val136_merge_hom]
  have hjoin := syndrome_join_assoc_comm_idem s1.syn s2.syn s3.syn
  refine ⟨h12, rfl, ?_, hjoin.2.1, ?_, hjoin.1⟩
  · rw [h12, h21]; omega
  · rw [h12_3, h1_23]; omega

/-! ## Pillar α: 4-State Regime-Coupled SEU Selection Bias & Certified Enclosure -/

/-- Explicit 4-state regime-coupled SEU outcome table `(err, status)`:
    states 0..2 are clean (`err ∈ {-1, +1, -1}`), state 3 experiences a
    regime-coupled corrected SEU (`err = +1, status = correctedSEU`). -/
def seuRegimeOutcomes : List (Int × SyndromeStatus) :=
  [(-1, .clean), (1, .clean), (-1, .clean), (1, .correctedSEU)]

def keepCleanOnly (xs : List (Int × SyndromeStatus)) : List (Int × SyndromeStatus) :=
  xs.filter fun p => decide (p.2 = .clean)

def keepConditionedValid (xs : List (Int × SyndromeStatus)) : List (Int × SyndromeStatus) :=
  xs.filter fun p => decide (p.2 ≠ .splitBrain)

def meanErr (xs : List (Int × SyndromeStatus)) : Rat :=
  let s : Int := xs.foldl (fun acc p => acc + p.1) 0
  (s : Rat) / (xs.length : Rat)

/-- Unconditional error mean is `0`, whereas dropping `CorrectedSEU` (`status == 0`
    post-selection) biases the conditional error mean strictly away from `0` to `-1/3`. -/
theorem seu_selection_shifts_zero_mean_error :
    seuRegimeOutcomes.length = 4 ∧
    meanErr seuRegimeOutcomes = 0 ∧
    (keepCleanOnly seuRegimeOutcomes).length = 3 ∧
    meanErr (keepCleanOnly seuRegimeOutcomes) = (-1 : Rat) / 3 ∧
    meanErr (keepCleanOnly seuRegimeOutcomes) ≠ 0 := by
  decide +kernel

structure SyndromeEnclosure where
  lo : Rat
  hi : Rat
  center : Rat
deriving DecidableEq, Repr

/-- Naive `status == 0` post-selection interval with radius `1/4` around the biased
    clean mean `-1/3`: gives `[-7/12, -1/12]`, excluding true `0`. -/
def naiveDropSeuInterval (xs : List (Int × SyndromeStatus)) (rad : Rat) : SyndromeEnclosure :=
  let c := meanErr (keepCleanOnly xs)
  { lo := c - rad, hi := c + rad, center := c }

/-- `condition_on_hardware_syndrome` stratifies across both `clean` and `correctedSEU`
    strata (`status != splitBrain`), restoring exact unbiased center and conservative
    enclosure bounds over the realized error support. -/
def conditionOnHardwareSyndrome (xs : List (Int × SyndromeStatus)) : SyndromeEnclosure :=
  let kept := keepConditionedValid xs
  let c := meanErr kept
  { lo := c - 1, hi := c + 1, center := c }

theorem syndrome_conditioning_enclosure_sound :
    let naive := naiveDropSeuInterval seuRegimeOutcomes ((1 : Rat) / 4)
    let cond := conditionOnHardwareSyndrome seuRegimeOutcomes
    naive.hi < 0 ∧
    cond.center = 0 ∧
    cond.lo ≤ 0 ∧ 0 ≤ cond.hi ∧
    (∀ p ∈ seuRegimeOutcomes, cond.lo ≤ (p.1 : Rat) ∧ (p.1 : Rat) ≤ cond.hi) := by
  decide +kernel

/-! ## Operational Soundness of `E421..E424` Contracts -/

inductive SiliconErrorCode where
  | ok
  | e421UnconditionedSEU
  | e422HardwareCensoringBias
  | e423SplitBrainExtraction
  | e424UnsyncedSpatialMerge
deriving DecidableEq, Repr

structure SiliconTermState where
  hasVoteProvenance : Bool
  syndromeConditioned : Bool
  filteredStatus0 : Bool
  splitBrainGuarded : Bool
  status : SyndromeStatus
  spatialMerged : Bool
  syndromeJoined : Bool
deriving DecidableEq, Repr

inductive SiliconAction where
  | fuseJointOrClinicalVerdict
  | extractRawValueOrBits
  | mergeParallelShards
deriving DecidableEq, Repr

inductive SiliconVerdict where
  | acceptedClinical
  | refusedHardwareSplitBrain
  | rejected (err : SiliconErrorCode)
deriving DecidableEq, Repr

def evalSiliconAction (st : SiliconTermState) (act : SiliconAction) : SiliconVerdict :=
  match act with
  | .fuseJointOrClinicalVerdict =>
      if st.filteredStatus0 then .rejected .e422HardwareCensoringBias
      else if st.hasVoteProvenance && !st.syndromeConditioned then .rejected .e421UnconditionedSEU
      else if st.status == .splitBrain then .refusedHardwareSplitBrain
      else .acceptedClinical
  | .extractRawValueOrBits =>
      if !st.splitBrainGuarded || st.status == .splitBrain then
        if st.splitBrainGuarded && st.status == .splitBrain then .refusedHardwareSplitBrain
        else .rejected .e423SplitBrainExtraction
      else .acceptedClinical
  | .mergeParallelShards =>
      if st.spatialMerged && !st.syndromeJoined then .rejected .e424UnsyncedSpatialMerge
      else if st.status == .splitBrain then .refusedHardwareSplitBrain
      else .acceptedClinical

theorem e421_rejects_unconditioned_seu (st : SiliconTermState)
    (hunc : st.filteredStatus0 = false)
    (hprov : st.hasVoteProvenance = true)
    (hnotcond : st.syndromeConditioned = false) :
    evalSiliconAction st .fuseJointOrClinicalVerdict = .rejected .e421UnconditionedSEU := by
  simp [evalSiliconAction, hunc, hprov, hnotcond]

theorem e422_rejects_status0_censoring (st : SiliconTermState)
    (hcens : st.filteredStatus0 = true) :
    evalSiliconAction st .fuseJointOrClinicalVerdict = .rejected .e422HardwareCensoringBias := by
  simp [evalSiliconAction, hcens]

theorem e423_rejects_split_brain_extraction (st : SiliconTermState)
    (hunguarded : st.splitBrainGuarded = false) :
    evalSiliconAction st .extractRawValueOrBits = .rejected .e423SplitBrainExtraction := by
  simp [evalSiliconAction, hunguarded]

theorem e424_rejects_unsynced_merge (st : SiliconTermState)
    (hm : st.spatialMerged = true) (hnj : st.syndromeJoined = false) :
    evalSiliconAction st .mergeParallelShards = .rejected .e424UnsyncedSpatialMerge := by
  simp [evalSiliconAction, hm, hnj]

theorem split_brain_fail_closed_preserved (st : SiliconTermState) (act : SiliconAction)
    (hsb : st.status = .splitBrain) :
    evalSiliconAction st act ≠ .acceptedClinical := by
  cases act <;> simp [evalSiliconAction, hsb]
  · cases st.filteredStatus0 <;> cases st.hasVoteProvenance <;> cases st.syndromeConditioned <;> decide
  · cases st.splitBrainGuarded <;> decide
  · cases st.spatialMerged <;> cases st.syndromeJoined <;> decide

theorem e421_e424_type_soundness (st : SiliconTermState) (act : SiliconAction)
    (hacc : evalSiliconAction st act = .acceptedClinical) :
    st.status ≠ .splitBrain ∧
    (act = .fuseJointOrClinicalVerdict →
      st.filteredStatus0 = false ∧ (st.hasVoteProvenance = true → st.syndromeConditioned = true)) ∧
    (act = .extractRawValueOrBits → st.splitBrainGuarded = true) ∧
    (act = .mergeParallelShards → (st.spatialMerged = true → st.syndromeJoined = true)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro hsb
    exact split_brain_fail_closed_preserved st act hsb hacc
  · intro hact; subst hact
    simp [evalSiliconAction] at hacc
    cases h1 : st.filteredStatus0 <;> cases h2 : st.hasVoteProvenance <;>
    cases h3 : st.syndromeConditioned <;> cases h4 : st.status <;>
      simp_all
  · intro hact; subst hact
    simp [evalSiliconAction] at hacc
    cases h1 : st.splitBrainGuarded <;> cases h2 : st.status <;> simp_all
  · intro hact; subst hact
    simp [evalSiliconAction] at hacc
    cases h1 : st.spatialMerged <;> cases h2 : st.syndromeJoined <;>
    cases h3 : st.status <;> simp_all

/-! ## Majority observation and conditional correctness

The reference is the fault-free specification for this invocation. It is external
to the voter. A single dissenting lane need not be the faulty one. -/

/-- Two replicas implement the reference on the entire accumulator. -/
def AtMostOneFault (ref a b c : Kulisch136) : Prop :=
  (a = ref ∧ b = ref) ∨ (a = ref ∧ c = ref) ∨ (b = ref ∧ c = ref)

/-- The observed data path implements the model on this particular vote. -/
def TrustedVoter (a b c observed : Kulisch136) : Prop :=
  observed = tmrVote136 a b c

theorem conditional_vote_correct {ref a b c observed : Kulisch136}
    (hv : TrustedVoter a b c observed) (hf : AtMostOneFault ref a b c) :
    observed = ref := by
  unfold TrustedVoter at hv
  rw [hv]
  funext i
  rcases hf with ⟨ha, hb⟩ | ⟨ha, hc⟩ | ⟨hb, hc⟩
  · simp [tmrVote136, tmrVoteLimb, ha, hb]
  · simp [tmrVote136, tmrVoteLimb, ha, hc]
  · by_cases h : a i = ref i <;> simp [tmrVote136, tmrVoteLimb, hb, hc, h]

/-- A strengthened obligation for promoting a conditioned status-1 observation
to a claim of exactness. The last two fields require independent evidence. -/
structure CorrectedVoteEvidence (st : SiliconTermState)
    (ref a b c observed : Kulisch136) : Prop where
  statusOne : tmrStatus136 a b c = 1
  statusBound : st.status = .correctedSEU
  tracked : st.hasVoteProvenance = true
  accepted : evalSiliconAction st .fuseJointOrClinicalVerdict = .acceptedClinical
  voter : TrustedVoter a b c observed
  replicas : AtMostOneFault ref a b c

theorem corrected_vote_evidence_sound {st : SiliconTermState} {ref a b c observed : Kulisch136}
    (e : CorrectedVoteEvidence st ref a b c observed) :
    st.syndromeConditioned = true ∧ observed = ref := by
  have h := e421_e424_type_soundness st .fuseJointOrClinicalVerdict e.accepted
  exact ⟨(h.2.1 rfl).2 e.tracked, conditional_vote_correct e.voter e.replicas⟩

/-- Reuse the single-lane theorem with the roles of reference and corruption
exchanged. The identical input triple supports opposite conclusions. -/
theorem correlated_majority_counterexample (ref bad : Kulisch136)
    (i : Fin LIMB_COUNT_R32) (hne : bad i ≠ ref i) :
    tmrStatus136 bad bad ref = 1 ∧ tmrSyndrome136 bad bad ref ≠ 0 ∧
    (siliconLiftKnowledge bad bad ref).accepted = true ∧
    (siliconLiftKnowledge bad bad ref).value = bad ∧
    bad ≠ ref ∧ AtMostOneFault bad bad bad ref ∧ ¬ AtMostOneFault ref bad bad ref := by
  obtain ⟨vote, status, syn⟩ :=
    (kulisch136_single_lane_burst_recovers_exact bad ref i (Ne.symm hne)).2.2
  have diff : bad ≠ ref := fun h => hne (congrFun h i)
  refine ⟨status, syn, ?_, ?_, diff, Or.inl ⟨rfl, rfl⟩, ?_⟩
  · simp [siliconLiftKnowledge, status]
  · simp [siliconLiftKnowledge, status, funext vote]
  · simp [AtMostOneFault, diff]

def lowWord (n : Int) : Kulisch136 := fun i => if i.val = 0 then n else 0

def conditionedVote : SiliconTermState :=
  { hasVoteProvenance := true, syndromeConditioned := true, filteredStatus0 := false
    splitBrainGuarded := true, status := .correctedSEU
    spatialMerged := false, syndromeJoined := false }

/-- The policy accepts the conditioned observation, yet no evidence for
reference 42 exists even when the voter implements the specification. -/
theorem conditioned_43_43_42 :
    evalSiliconAction conditionedVote .fuseJointOrClinicalVerdict = .acceptedClinical ∧
    tmrStatus136 (lowWord 43) (lowWord 43) (lowWord 42) = 1 ∧
    TrustedVoter (lowWord 43) (lowWord 43) (lowWord 42) (lowWord 43) ∧
    CorrectedVoteEvidence conditionedVote (lowWord 43)
        (lowWord 43) (lowWord 43) (lowWord 42) (lowWord 43) ∧
    ¬ CorrectedVoteEvidence conditionedVote (lowWord 42)
        (lowWord 43) (lowWord 43) (lowWord 42) (lowWord 43) := by
  obtain ⟨status, _, _, _, _, majority, excluded⟩ :=
    correlated_majority_counterexample (lowWord 42) (lowWord 43) ⟨0, by decide⟩
      (by simp [lowWord])
  have hv : TrustedVoter (lowWord 43) (lowWord 43) (lowWord 42) (lowWord 43) := by
    unfold TrustedVoter
    funext i
    simp [tmrVote136, tmrVoteLimb]
  exact ⟨rfl, status, hv, ⟨status, rfl, rfl, rfl, hv, majority⟩, fun e => excluded e.replicas⟩

end Sounio.SCSyndromeSelectiveEpistemic
