# ADR-053: Hardware-Syndrome Selective Epistemic Conditioning (`α + γ + Silício`)

- **Status:** Accepted
- **Date:** 2026-12-17
- **Builds On:** ADR-040 (`E361..E365` selective conditioning), ADR-049 (`Kulisch136Acc`, `EpistemicSiliconVote`, `SiliconKnowledgeF64`), ADR-050 (Pure-kernel Lean 4 TCB)

## Context

ADR-049 unified 136-limb radix-`2^32` exact arithmetic with 3-lane bitwise TMR voting (`EpistemicSiliconVote`) and lifted hardware outcomes into `SiliconKnowledgeF64`, distinguishing `status = 0` (clean unanimous vote), `status = 1` (`CorrectedSEU` with nonzero fault syndrome), and `status = 2` (`SplitBrain` fail-closed disagreement).

However, when hardware-voted measurements enter downstream selective epistemic fusion (`fuse_joint*`, `fuse_seq`) or PBPK clinical safety gates (`circ28` / Cypher DES), three coupling hazards arise across selective inference (`α`), spatial shard reduction (`γ`), and silicon fault provenance (`Silício`):

1. **Unconditioned CorrectedSEU provenance (`E421`):** Physical single-event upsets can correlate with operating regime (thermal/voltage stress, workload spikes). Treating a `CorrectedSEU` reading as unconditioned data in GLS fusion or clinical verdict gates understates conditional variance and miscalibrates safety margins.
2. **Selective hardware censoring bias (`E422`):** Filtering a cohort by `vote.status == 0` (discarding `CorrectedSEU` runs) induces post-selection bias. On a 4-state regime-coupled SEU distribution with unconditional error mean `0`, dropping `status == 1` shifts the surviving error mean to `-1/3 ≠ 0`.
3. **Fail-open `SplitBrain` extraction (`E423`):** Reading `.value` or `.raw_bits` on `SiliconKnowledgeF64` (or `.voted_bits` on a `status == 2` path) without `unwrap_silicon_safe` or an explicit fail-closed `RefusedHardwareSplitBrain` guard leaks untrusted bits.
4. **Unsynced spatial shard reduction (`E424`):** Merging parallel SLR/GPU `Kulisch136Acc` accumulators (`kulisch136_merge_*`) without homomorphic lattice join (`syndrome_join` / `syndrome_join_votes` / `kulisch136_merge_with_syndrome`) drops fault provenance across spatial tiles.

## Decision

1. **Typechecker Contracts (`E421..E424`):** Enforce all four contracts statically in `self-hosted/check/check.sio`, integrated with `epi40` selective provenance and `adr053_chk_fn_inplace`.
2. **Stdlib Combinators (`stdlib/hardware/epistemic_kulisch_tmr.sio`):**
   - `syndrome_join` / `syndrome_join_votes` / `kulisch136_merge_with_syndrome`: bounded join-semilattice `(Clean < CorrectedSEU < SplitBrain)` homomorphism over `Kulisch136Acc` shards.
   - `unwrap_silicon_safe` & `HardwareClinicalVerdict::RefusedHardwareSplitBrain`: fail-closed extraction.
   - `silicon_observation_to_fused`, `condition_on_hardware_syndrome`, `fuse_syndrome_conditioned`, `pbpk_clinical_verdict`: syndrome-conditioned GLS fusion and clinical safety gating.
3. **Pure-Kernel Lean 4 Formalization (`formal/SCSyndromeSelectiveEpistemic.lean`):**
   - Zero `axiom`, zero `sorry`, zero `native_decide`.
   - Mechanizes `syndrome_join_assoc_comm_idem`, `merge_syndrome_homomorphism`, `seu_selection_shifts_zero_mean_error`, `syndrome_conditioning_enclosure_sound`, and `e421_e424_type_soundness`.
