<!-- docs:meta
topic_id: repo.docs.decisions.adr-053-hardware-syndrome-selective-epistemic-conditioning
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-053-hardware-syndrome-selective-epistemic-conditioning
-->

# ADR-053: Hardware-Syndrome Selective Epistemic Conditioning (`α + γ + Silício`)

- **Status:** Accepted
- **Date:** 2026-12-17
- **Builds On:** ADR-040 (`E361..E365` selective conditioning), ADR-049 (`Kulisch136Acc`, `EpistemicSiliconVote`, `SiliconKnowledgeF64`), ADR-050 (Pure-kernel Lean 4 TCB)

## Diagnostic migration

The original Train 25 commits and receipt use E421–E425. Main already assigns those numbers to persistent services. The integrated checker uses E441–E445 in the same order. E445 covers the exactness obligation previously called E425.

## Context

ADR-049 unified 136-limb radix-`2^32` exact arithmetic with 3-lane bitwise TMR voting (`EpistemicSiliconVote`) and lifted hardware outcomes into `SiliconKnowledgeF64`, distinguishing `status = 0` (clean unanimous vote), `status = 1` (`CorrectedSEU` with nonzero fault syndrome), and `status = 2` (`SplitBrain` fail-closed disagreement).

However, when hardware-voted measurements enter downstream selective epistemic fusion (`fuse_joint*`, `fuse_seq`) or PBPK clinical safety gates (`circ28` / Cypher DES), four coupling hazards arise across selective inference (`α`), spatial shard reduction (`γ`), and silicon fault provenance (`Silício`):

1. **Unconditioned CorrectedSEU provenance (`E441`):** Replica disagreements can correlate with operating regime (thermal/voltage stress, workload spikes). Treating a `CorrectedSEU` reading as unconditioned data in GLS fusion or clinical verdict gates can understate conditional variance and miscalibrate safety margins.
2. **Selective hardware censoring bias (`E442`):** Filtering a cohort by `vote.status == 0` (discarding `CorrectedSEU` runs) can induce post-selection bias. On a 4-state regime-coupled SEU distribution with unconditional error mean `0`, dropping `status == 1` shifts the surviving error mean to `-1/3 ≠ 0`.
3. **Fail-open `SplitBrain` extraction (`E443`):** Reading `.value` or `.raw_bits` on `SiliconKnowledgeF64` (or `.voted_bits` on a `status == 2` path) without `unwrap_silicon_safe` or an explicit fail-closed `RefusedHardwareSplitBrain` guard leaks untrusted bits.
4. **Unsynced spatial shard reduction (`E444`):** Merging parallel SLR/GPU `Kulisch136Acc` accumulators (`kulisch136_merge_*`) without homomorphic lattice join (`syndrome_join` / `syndrome_join_votes` / `kulisch136_merge_with_syndrome`) drops fault provenance across spatial tiles.

### What a majority establishes

The legacy name `CorrectedSEU` denotes an observed majority with a dissenting
lane. The lane mask identifies disagreement. It establishes neither a physical
cause nor which value implements the fault-free specification.

Consider three accumulators with low words (43, 43, 42) and all other limbs zero.
The vote returns 43 with status 1 and a nonzero syndrome. With reference 43 the
third lane is wrong. With reference 42 the first two lanes share an error.
The voter, observed inputs, syndrome and conditioning decision are identical.
Even a faithful voter accepts the wrong value in the second case.

## Decision

1. **Typechecker Contracts (`E441..E444`):** Enforce all four contracts statically in `self-hosted/check/check.sio`, integrated with `epi40` selective provenance and `adr053_chk_fn_inplace`.
2. **Stdlib Combinators (`stdlib/hardware/epistemic_kulisch_tmr.sio`):**
   - `syndrome_join` / `syndrome_join_votes` / `kulisch136_merge_with_syndrome`: bounded join-semilattice `(Clean < CorrectedSEU < SplitBrain)` homomorphism over `Kulisch136Acc` shards.
   - `unwrap_silicon_safe` & `HardwareClinicalVerdict::RefusedHardwareSplitBrain`: fail-closed extraction.
   - `silicon_observation_to_fused`, `condition_on_hardware_syndrome`, `fuse_syndrome_conditioned`, `pbpk_clinical_verdict`: syndrome-conditioned GLS fusion and clinical safety gating. `silicon_observation_to_fused` stores `base_u` as standard uncertainty and keeps confidence in `[0, 1]`. Split-brain refusal stays on `accepted`/`status`. `condition_on_hardware_syndrome` writes the added residual onto the observation reading so later fusion reconstructs it; already-fused packets are refused rather than given a scalar inflation.
3. **Pure-Kernel Lean 4 Formalization (`formal/SCSyndromeSelectiveEpistemic.lean`):**
   - Zero `axiom`, zero `sorry`, zero `native_decide`.
   - Mechanizes `syndrome_join_assoc_comm_idem`, `merge_syndrome_homomorphism`, `seu_selection_shifts_zero_mean_error`, `syndrome_conditioning_enclosure_sound`, and `e441_e444_type_soundness`.

### Obligation for claims of exactness

For a status-1 result, preserve the observed vote and its syndrome. A consumer
claiming that the voted accumulator equals the fault-free result MUST carry
the following evidence for the same invocation and reference specification.

1. Track vote provenance and satisfy the existing conditioning and censoring
   policy for fusion or verdict use.
2. Establish `TrustedVoter` by justifying that the observed data path implements
   the modeled vote for those inputs, including delivery of its result.
3. Establish `AtMostOneFault` under an explicit fault model. At least two entire
   replicas must match the reference. Agreement between replicas alone cannot
   discharge this obligation. Account for shared inputs and common-mode faults.

If either hardware premise is unavailable, retain the observation and withhold
the exactness claim. If a consumer requires exactness, refuse that use. Record
any assumed premises with the claim. Conditioning and shard joins cannot
supply missing hardware evidence. Status 2 remains fail-closed. Unanimity alone
also cannot rule out a shared error.

In `formal/SCSyndromeSelectiveEpistemic.lean`, `CorrectedVoteEvidence` specifies
this stronger contract. `corrected_vote_evidence_sound` proves conditioning and
equality to the reference using `conditional_vote_correct`.
`correlated_majority_counterexample` and `conditioned_43_43_42` show why the
existing policy alone is insufficient. The model uses ADR-049's 136-limb vote.
It does not verify an RTL implementation, establish physical independence, or
certify statistical calibration. E441–E444 enforce the existing policy. E445 adds a separate check for exactness.

### Native enforcement (E445)

A direct `require_exact` on a value carrying hardware provenance is refused.
To test the stronger claim for a corrected packet, supply a fresh independent
reference and handle a false result explicitly.

```sounio
let exact = silicon_claim_exact(vote, &a, &b, &c, &expected,
    condition_on_hardware_syndrome(obs, vote, prior, bound))
if !exact { return 1 }
```

The native checker requires four distinct named immutable borrows, and an
inline conditioning call using the same vote binding. A previously conditioned
value alone cannot establish that binding. E442 still applies to censoring.
The library checks that conditioning succeeded, requires status 1 and a nonzero
syndrome, and replays the vote against all five observed packet fields.
At least two full accumulators must each equal the supplied reference across
all 136 limbs and the four special-value flags. The Boolean result concerns
this packet and reference only. The packet exposes rounded bits, so replay
cannot attest an unobserved internal hardware accumulator.

The caller must justify the origin of the reference and the correspondence
between the inputs, observation and invocation. Distinct identifiers cannot
establish physical independence or exclude copied data. The static check is
scoped to direct calls and tracked provenance. It does not provide general
alias analysis or certify the statistical model. The existing extraction,
fusion and clinical APIs retain their prior semantics.
