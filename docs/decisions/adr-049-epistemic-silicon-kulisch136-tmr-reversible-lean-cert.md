<!-- docs:meta
topic_id: repo.docs.decisions.adr-049-epistemic-silicon-kulisch136-tmr-reversible-lean-cert
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-049-epistemic-silicon-kulisch136-tmr-reversible-lean-cert
-->

# ADR-049: Epistemic Silicon Triad — Unified 250 MHz Radix-2^32 TMR Superaccumulator, O(1) Reversible Unaccumulation, and Per-Compilation Lean 4 Certificates

- **Status:** Accepted
- **Date:** 2026-12-16
- **Supersedes / Unifies:** ADR-048 (`KulischF64DotAcc` + `tmr_syndrome_i64` split kernels)

## Context

In ADR-048, the 144-limb radix-`2^30` dot-product kernel achieved `II = 1` on Xilinx Alveo U250 hardware, but its routed `DATA_CLK` dropped from the requested `250 MHz` to `131.3 MHz` due to `/30` / `%30` arithmetic and a `2,305`-fanout routing path over `ARRAY_PARTITION complete dim=1` across all 144 `limbs`. Meanwhile, the exact dot product and audited TMR datapath lived in two separate kernels without lifting silicon fault syndromes into `Knowledge<f64>`.

## Decision

1. **Pillar I — Unified Epistemic Silicon Superaccumulator (`@epistemic_silicon`, `E415..E417`):**
   - Replace the 144-limb radix-`2^30` array with a 136-limb radix-`2^32` (`4,352`-bit) `Kulisch136Acc`.
   - In HLS C++, schedule streaming accumulation across a 4-phase × 8-cyclic-bank LUTRAM (`int64_t bank[4][8][18]`, `#pragma HLS DEPENDENCE variable=accX.bank inter distance=4 true`), replacing `/30`/`%30` with power-of-two shifts and masks and keeping three unmerged `kulisch136_lane_arith` cores (`#pragma HLS INLINE off`, `#pragma HLS FUNCTION_INSTANTIATE variable=lane_id`).
   - Lift voted bits and bitwise TMR status into `Knowledge<f64>` (`silicon_lift_knowledge_f64`): `status=0` (unanimous clean), `status=1` (single-lane SEU corrected with nonzero syndrome & `1e-16` uncertainty), `status=2` (split-brain fail-closed refusal).
2. **Pillar II — $O(1)$ Reversible Counterfactual Unaccumulation (`E418..E419`):**
   - `kulisch136_unadd_bits` subtracts an exact `106`-bit summand product directly in the superaccumulator across 600+ orders of magnitude, forbidden on rounded floats or sealed accumulators (`E418`) and requiring `kulisch136_operands_finite_bits` (`E419`).
3. **Pillar III — Per-Compilation Lean 4 Translation Certificates (`--emit-lean-cert`, `E420`):**
   - Emit standalone, zero-axiom, zero-`sorry`, zero-`native_decide` Lean 4 certificates anchored by `formal/SCEpistemicSiliconTriad.lean`.
