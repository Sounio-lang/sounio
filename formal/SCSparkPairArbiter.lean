/-
  formal/SCSparkPairArbiter.lean

  Pure-kernel Lean 4 formalization for Pillar VIII:
  Spark Pair Arbiter Mutual Exclusion State Machine
  (`docs/internal/garden/seeds/2026-08-31-spark-pair-arbiter.md`).

  Zero custom axioms, zero `sorry`, zero `native_decide`.
-/

namespace SCSparkPairArbiter

/-! ## 1. Eleven-state Phase-1 arbiter state machine -/

inductive ArbiterState where
  | uninitialized
  | slurmOwned
  | drainingSlurm
  | slurmQuiescent
  | detachingSlurmd
  | k8sReserving
  | k8sOwned
  | k8sReleasing
  | verifyingGpuClean
  | slurmRestoring
  | recoveryRequired
  deriving DecidableEq, Repr

inductive MaterialDisposition where
  | slurmGranted
  | k8sGranted
  | noneGranted
  deriving DecidableEq, Repr

def disposition : ArbiterState → MaterialDisposition
  | .slurmOwned => .slurmGranted
  | .k8sOwned => .k8sGranted
  | _ => .noneGranted

theorem material_mutual_exclusion (s : ArbiterState) :
    ¬ (disposition s = .slurmGranted ∧ disposition s = .k8sGranted) := by
  intro ⟨h1, h2⟩
  rw [h1] at h2
  cases h2

theorem transient_and_recovery_grant_nothing (s : ArbiterState)
    (hSlurm : s ≠ .slurmOwned) (hK8s : s ≠ .k8sOwned) :
    disposition s = .noneGranted := by
  cases s <;> first | contradiction | rfl

/-! ## 2. Fact frames, transitions, fencing epochs, and TP2 admission -/

structure ArbiterConfig where
  state : ArbiterState
  epoch : Nat
  deriving DecidableEq, Repr

structure FactFrame where
  epoch : Nat
  ambiguous : Bool
  leaseExpired : Bool
  spark3c59Drained : Bool
  spark8e54Drained : Bool
  activeSlurmJobs : Nat
  slurmdPodsAbsent : Bool
  slurmdPodsPresent : Bool
  hostReceiptsValid : Bool
  watchdogsBound : Bool
  bpfFenced : Bool
  cgroupsEmpty : Bool
  reservationPods : Nat
  leaseCasOk : Bool
  requestK8s : Bool
  requestSlurm : Bool
  recoveryClean : Bool
  deriving DecidableEq, Repr

def k8sTp2Ready (f : FactFrame) : Bool :=
  f.spark3c59Drained &&
  f.spark8e54Drained &&
  (f.activeSlurmJobs == 0) &&
  f.slurmdPodsAbsent &&
  f.hostReceiptsValid &&
  f.watchdogsBound &&
  f.bpfFenced &&
  f.cgroupsEmpty &&
  (f.reservationPods == 2) &&
  f.leaseCasOk &&
  !f.leaseExpired

def slurmPairReady (f : FactFrame) : Bool :=
  !f.spark3c59Drained &&
  !f.spark8e54Drained &&
  f.slurmdPodsPresent &&
  f.hostReceiptsValid &&
  f.watchdogsBound &&
  f.leaseCasOk &&
  !f.leaseExpired

def nextEpoch (cur seen : Nat) : Nat :=
  if seen < cur then cur else seen

def stepState (curEpoch : Nat) (s : ArbiterState) (f : FactFrame) : ArbiterState :=
  match s with
  | .uninitialized =>
    if slurmPairReady f then .slurmOwned else .uninitialized
  | .slurmOwned =>
    if !slurmPairReady f then .recoveryRequired
    else if f.requestK8s then .drainingSlurm
    else .slurmOwned
  | .drainingSlurm =>
    if f.spark3c59Drained && f.spark8e54Drained && f.activeSlurmJobs == 0 then
      .slurmQuiescent
    else .drainingSlurm
  | .slurmQuiescent =>
    if f.spark3c59Drained && f.spark8e54Drained && f.activeSlurmJobs == 0 && f.bpfFenced then
      .detachingSlurmd
    else .recoveryRequired
  | .detachingSlurmd =>
    if f.slurmdPodsAbsent && f.cgroupsEmpty && f.hostReceiptsValid then
      .k8sReserving
    else .recoveryRequired
  | .k8sReserving =>
    if k8sTp2Ready f then .k8sOwned else .recoveryRequired
  | .k8sOwned =>
    if f.leaseExpired then .recoveryRequired
    else if f.requestSlurm then .k8sReleasing
    else if k8sTp2Ready f then .k8sOwned
    else .recoveryRequired
  | .k8sReleasing =>
    if f.reservationPods == 0 && f.bpfFenced then .verifyingGpuClean
    else .recoveryRequired
  | .verifyingGpuClean =>
    if f.cgroupsEmpty && f.hostReceiptsValid then .slurmRestoring
    else .recoveryRequired
  | .slurmRestoring =>
    if slurmPairReady f then .slurmOwned else .recoveryRequired
  | .recoveryRequired =>
    if decide (curEpoch < f.epoch) && f.recoveryClean && slurmPairReady f then .slurmOwned
    else .recoveryRequired

def step (cfg : ArbiterConfig) (f : FactFrame) : ArbiterConfig :=
  if f.epoch < cfg.epoch || f.ambiguous then
    { state := .recoveryRequired, epoch := cfg.epoch }
  else
    { state := stepState cfg.epoch cfg.state f, epoch := nextEpoch cfg.epoch f.epoch }

theorem fencing_epoch_monotone (cfg : ArbiterConfig) (f : FactFrame) :
    cfg.epoch ≤ (step cfg f).epoch := by
  unfold step nextEpoch
  split
  · dsimp; omega
  · dsimp; split <;> omega

theorem stale_epoch_or_ambiguous_forces_recovery (cfg : ArbiterConfig) (f : FactFrame)
    (h : f.epoch < cfg.epoch ∨ f.ambiguous = true) :
    (step cfg f).state = .recoveryRequired := by
  unfold step
  have hcond : (decide (f.epoch < cfg.epoch) || f.ambiguous) = true := by
    rcases h with hlt | hamb
    · simp [hlt]
    · simp [hamb]
  simp [hcond]

theorem lease_expiry_never_resumes_slurm (cfg : ArbiterConfig) (f : FactFrame)
    (hState : cfg.state = .k8sOwned) (hExp : f.leaseExpired = true) :
    (step cfg f).state = .recoveryRequired := by
  unfold step
  split
  · rfl
  · simp [hState, stepState, hExp]

theorem asymmetric_spark_pair_refuses_k8s_tp2 (_cfg : ArbiterConfig) (f : FactFrame)
    (hAsym : f.spark3c59Drained = false ∨ f.spark8e54Drained = false) :
    k8sTp2Ready f = false := by
  unfold k8sTp2Ready
  rcases hAsym with h1 | h2
  · simp [h1]
  · simp [h2]

theorem no_silent_tp1_fallback (_cfg : ArbiterConfig) (f : FactFrame)
    (hTp1 : f.reservationPods = 1) :
    k8sTp2Ready f = false := by
  unfold k8sTp2Ready
  simp [hTp1]

theorem k8sReserving_refuses_tp1_and_asymmetric (cfg : ArbiterConfig) (f : FactFrame)
    (hState : cfg.state = .k8sReserving)
    (hBad : f.spark3c59Drained = false ∨ f.spark8e54Drained = false ∨ f.reservationPods = 1) :
    (step cfg f).state = .recoveryRequired := by
  unfold step
  split
  · rfl
  · have hnot : k8sTp2Ready f = false := by
      rcases hBad with h1 | h2 | h3
      · exact asymmetric_spark_pair_refuses_k8s_tp2 cfg f (Or.inl h1)
      · exact asymmetric_spark_pair_refuses_k8s_tp2 cfg f (Or.inr h2)
      · exact no_silent_tp1_fallback cfg f h3
    simp [hState, stepState, hnot]

theorem slurmOwned_invalid_authority_forces_recovery (cfg : ArbiterConfig) (f : FactFrame)
    (hState : cfg.state = .slurmOwned) (hBad : slurmPairReady f = false) :
    (step cfg f).state = .recoveryRequired := by
  unfold step
  split
  · rfl
  · simp [hState, stepState, hBad]

theorem recovery_exit_requires_newer_epoch (cfg : ArbiterConfig) (f : FactFrame)
    (hState : cfg.state = .recoveryRequired)
    (hExit : (step cfg f).state ≠ .recoveryRequired) :
    cfg.epoch < f.epoch := by
  unfold step at hExit
  split at hExit
  · contradiction
  · simp [hState, stepState] at hExit
    exact hExit.1

end SCSparkPairArbiter
