# Year-2 Wave-2 Audit Dossier (Pillars V + VI + VII + VIII)

**Date:** `2026-12-31`
**Branch:** `feat/year2-wave2-convergence-xor-fermentation-spark` (base: `origin/main@71016f27f8`)
**Compiler (`MEASURED`):** `./bin/souc --version` → `3.0.0 (madaros 98e115d1)` (`Madaros v0.80.0`)
**Epistemic Discipline:** Per [`FOUNDER_INTENT.md`](../../FOUNDER_INTENT.md), every claim below is labeled `MEASURED`, `DERIVED`, `OBSERVED`, or `NOT ESTABLISHED`.

---

## 1. Pillar V — Executable Convergence Detector

- **Lean 4 (pure kernel):** [`formal/SCConvergenceDetector.lean`](../../formal/SCConvergenceDetector.lean) — **26** headline theorems registered in [`formal/AxiomReport.lean`](../../formal/AxiomReport.lean) (`NON_STD = 0`, `sorryAx = 0`, no `Classical.choice`, no `native_decide`; adds `comp`/`act_comp` closure, `sameOrbit_trans`, `sameOrbit_equivalence`, and concrete `swapPairGauge` witness).
- **Sounio executable:** [`tools/convergence/convergence_detector.sio`](../../tools/convergence/convergence_detector.sio)
- **C++23 oracle:** [`tests/oracles/convergence/convergence_detector_twin.cpp`](../../tests/oracles/convergence/convergence_detector_twin.cpp) (`-std=c++23 -O2 -Wall -Wextra -Werror`)
- **Gate:** [`scripts/ci/convergence_detector_blind_gate.sh`](../../scripts/ci/convergence_detector_blind_gate.sh)
- **Evidence (`MEASURED`):**
  - Byte-for-byte parity Sounio == C++23 oracle: `ZD4_ACTIVE=14`, `ZD4_ISOLATED=1`, `ZD4_EDGES=42`, `ZD4_MIN_DEG=6`, `ZD4_MAX_DEG=6`, `ZD4_TRIANGLES=0`, `ZD4_FOUR_CYCLES=210`, `ZD4_CODE_N=42`, `ZD4_CODE_K=29`, `ZD4_CODE_D=4` (`DERIVED` from `stdlib/algebra/cayley_dickson.sio::cd_sigma(i, j, 4)` without hardcoded edge tables).
  - Scrambled crown `H_7 ⊔ K_1` (isolated vertex moved `8 -> 3`): `BLIND_COLLISION=1`, `BLIND_TIER=1` (`Hypothesis` ceiling), `LLM_TIER=1`, `NO_WITNESS_TIER=1`, `BIJECTION_VERIFIED=1`, `PROVED_TIER=2` (`WitnessedIsomorphism`).
  - 1-edge sabotage `(1, 10)` removed: `SABOTAGE_EDGES=41`, `SABOTAGE_MIN_DEG=5`, `SABOTAGE_COLLISION=0`.
  - Level-5 CD collapse: `ZD5_EDGES=294`, `ZD5_TRIANGLES=1092`, `ZD5_WITNESS_2_11_26=1`, `ZD5_DISTANCE=3`.
  - Cross-domain order-dependence probe (under declared `ALGEBRA_GAUGE=OPERATION_PRESERVING_ISOMORPHISM` comparing genuine binary `ddi_compose(a, b) = (a * 750) / 1000 + b - (a * b) / 5000` left-alternativity `(x ⋆ x) ⋆ y` vs `x ⋆ (x ⋆ y)`): `OCT_ASSOC_FAILS=168`, `OCT_ALT_FAILS=0`, `DDI_ORDER_DIFF=1`, `DDI_ALT_FAILS=1`, `CROSS_DOMAIN_ORBIT_REFUSED=1`, `DIGEST=3962850863`.
- **`NOT ESTABLISHED`:** General graph isomorphism outside declared domain gauges; any biological isomorphism between octonions and CYP3A4 pharmacology.

---

## 2. Pillar VI — `XorConvolution(bits, twist)` + Native Madaros *Zero of Encounter*

- **Lean 4 (pure kernel):** [`formal/SCXorZeroEncounter.lean`](../../formal/SCXorZeroEncounter.lean) — **14** headline theorems registered in `AxiomReport.lean` (`NON_STD = 0`, `sorryAx = 0`, no `native_decide`).
- **Sounio executable:** [`demos/year2_wave2_pillars/xor_zero_encounter_vertical.sio`](xor_zero_encounter_vertical.sio) (pure native Madaros, zero `lean_single` fallback).
- **Compile-fail control:** [`tests/compile-fail/year2_zero_event_direct_forge.sio`](../../tests/compile-fail/year2_zero_event_direct_forge.sio) (`//@ requires: madaros`, refused with exact `error[E176]` via `scripts/lib/classify_compile.sh`).
- **C++23 oracle:** [`tests/oracles/xor_zero/xor_zero_encounter_twin.cpp`](../../tests/oracles/xor_zero/xor_zero_encounter_twin.cpp)
- **Gate:** [`scripts/ci/xor_zero_encounter_native_gate.sh`](../../scripts/ci/xor_zero_encounter_native_gate.sh)
- **Evidence (`MEASURED`):**
  - `bits = 1..5` direct vs displacement reduction: `MISMATCHES=0` across all dimensions `2, 4, 8, 16, 32`; `NEG_SIGNS = 1, 6, 28, 120, 496`; `LEFT_SQ=1` for all `bits = 1..5`; `COCYCLE=1` for `bits = 1, 2`; `COCYCLE=0` with counterexample `CEX=1,2,4` for `bits = 3, 4, 5`.
  - Sedenion zero-divisor encounter `(e3 + e10) * (e6 - e15)`: `ZD_NORM_Z=2 ZD_NORM_W=2 ZD_NORM_PROD=0`.
  - Exact `Kulisch136Acc` subnormal underflow `2^-538 * 2^-538 = 2^-1076`: `KULISCH_ROUNDED_BITS=0 LIMB_IDX=33 LIMB_VAL=65536` (kept separate from `ze_rounded_f64` because `2^-1076` is below `f64` representation).
  - Exact `f64`-representable TwoSum absorption witness for `ze_rounded_f64`: `(1.0 + 2^-100) - 1.0 = 0.0` with lost residual `2^-100` (`ZE_ROUNDED_RESIDUAL_BITS=4156821690837794816`).
  - Five distinct `ZeroReceiptF64` encounters sharing surface `0.0`: `ZE_FLAGS=1,2,4,8,16`, `ALL_ZERO_SURFACE=1`, `DISTINCT_PROVENANCE=1`, `DISCHARGE_OK=1`.
- **`NOT ESTABLISHED`:** Performance/ISA lowering claims or vector-permutation speedups for `XorConvolution`.

---

## 3. Pillar VII — Generic `PathKnowledge<T, P>` & HMAC-SHA256 Epistemic Fermentation

- **Lean 4 (pure kernel):** [`formal/SCEpistemicFermentation.lean`](../../formal/SCEpistemicFermentation.lean) — **9** headline theorems registered in `AxiomReport.lean` (`NON_STD = 0`, `sorryAx = 0`, no `native_decide`).
- **Authority module:** [`demos/year2_wave2_pillars/fermentation_authority.sio`](fermentation_authority.sio) (private generic `struct PathKnowledge<T, P>` with `path_witness: P` and private RFC 2104 `hmac_sha256` seal via `stdlib/crypto/sha256.sio`).
- **Clinical data driver:** [`demos/year2_wave2_pillars/epistemic_fermentation_clinical.sio`](epistemic_fermentation_clinical.sio) on [`datasets/san_real_patient/processed.cleveland.data`](../../datasets/san_real_patient/processed.cleveland.data).
- **Staged compile-fail controls:** [`compile_fail/year2_fermentation_wrong_path_arg.sio`](compile_fail/year2_fermentation_wrong_path_arg.sio) (refused with `error[E009]`: expected `DirectAssay`, found `ModelImputed`) and [`compile_fail/year2_fermentation_forge_private_seal.sio`](compile_fail/year2_fermentation_forge_private_seal.sio) (refused with `error[E176]`: private struct constructor).
- **C++23 oracle:** [`tests/oracles/fermentation/epistemic_fermentation_twin.cpp`](../../tests/oracles/fermentation/epistemic_fermentation_twin.cpp) (standalone FIPS 180-4 SHA-256 + RFC 2104 HMAC-SHA256).
- **Gate:** [`scripts/ci/epistemic_fermentation_sealed_gate.sh`](../../scripts/ci/epistemic_fermentation_sealed_gate.sh)
- **Evidence (`MEASURED`):**
  - `CLEVELAND_ROWS=303`, `DIRECT_ASSAY_COUNT=299`, `DIRECT_ZERO_COUNT=176`, `MODEL_IMPUTED_COUNT=4` (`?` rows including row `166`).
  - `FIRST_DIRECT_ZERO_ROW=0`, `FIRST_DIRECT_ZERO_SEAL_U32=591713625`.
  - `FIRST_IMPUTED_ROW=166`, `FIRST_IMPUTED_SEAL_U32=2571629877`.
  - `SAMPLE_ROW0_DIRECT_SEAL_U32=591713625` vs `SAMPLE_ROW0_IMPUTED_SEAL_U32=2089008411` (`SAME_SURFACE=1`, `DISTINCT_SEAL_SAME_ROW=1`).
  - `SEALS_VERIFIED=1`, `TAMPER_DETECTED=1`, `JOIN_NO_UPGRADE=1`, `DISCHARGE_OK=1`.
- **Key disclosure (`OBSERVED`):** `fermentation_authority.sio` uses a deterministic, public ASCII witness key (`"SOUNIO-FERMENT26"`) inside source so verifiers can reproduce every HMAC byte-for-byte. This proves module-private opacity (`E176`) + real RFC 2104 integrity sealing/tamper detection, **not** an external HSM or cryptographic secret store.
- **`NOT ESTABLISHED`:** Clinical validity or dosing recommendations from the Cleveland `ca` column.

---

## 4. Pillar VIII — `Spark Pair Arbiter` & Live Cross-Arch `x86-64 ↔ ARM64 GB10 Spark` `Kulisch136` Fusion

- **Lean 4 (pure kernel):** [`formal/SCSparkPairArbiter.lean`](../../formal/SCSparkPairArbiter.lean) — **10** headline theorems registered in `AxiomReport.lean` (`NON_STD = 0`, `sorryAx = 0`, no `native_decide`; adds `slurmOwned_invalid_authority_forces_recovery` and `recovery_exit_requires_newer_epoch`).
- **Policy executable:** [`demos/year2_wave2_pillars/spark_pair_arbiter_policy.sio`](spark_pair_arbiter_policy.sio) (`ARBITER_PASSED=30`, `ARBITER_TOTAL=30`, `LIVE_ASYM_3C59_MIX_8E54_DRAIN_STATE=10`, `TP1_FALLBACK_STATE=10`, `LEASE_EXPIRY_STATE=10`; includes same-epoch recovery refusal, strictly-newer-epoch recovery exit, `SLURM_OWNED` invalid-authority refusal, and unknown-state `s=99`/`s=-5` refusal `-1`).
- **Cross-arch shard executable:** [`demos/year2_wave2_pillars/cross_arch_kulisch136_shard.sio`](cross_arch_kulisch136_shard.sio)
- **C++23 fusion oracle:** [`tests/oracles/spark_cross_arch/spark_arbiter_cross_arch_twin.cpp`](../../tests/oracles/spark_cross_arch/spark_arbiter_cross_arch_twin.cpp)
- **Gate:** [`scripts/ci/spark_arbiter_cross_arch_gate.sh`](../../scripts/ci/spark_arbiter_cross_arch_gate.sh) (offline build-verify + `--live-slurm-spark`).
- **Evidence (`MEASURED`, 2026-12-31):**
  - `shard_x86.elf`: **197,064 bytes**, static ELF64, `e_machine=62` (`EM_X86_64`).
  - `shard_a64.elf`: **105,064 bytes**, static ELF64, `e_machine=183` (`EM_AARCH64`).
  - Live Slurm execution on physical Grace-Blackwell GB10 node **`gpuorangefs-multi-spark-3c59`** (`-p gpu-orangefs`, `uname -m` = `aarch64`): byte-for-byte identical shard limbs and TMR syndromes vs `x86-64`.
  - Cross-arch fusion (`x86-64` Shard 0 ⊕ `aarch64 GB10` Shard 1):
    - `S0_STATUS=1`, `S0_LANE_MASK=1`, `S0_SYNDROME=324419152112517121`, `S0_LIMB_67=4228907704`, `S0_LIMB_68=37252902`
    - `S1_STATUS=1`, `S1_LANE_MASK=4`, `S1_SYNDROME=432506092925222914`, `S1_LIMB_67=-4228885604`, `S1_LIMB_68=-37252902`
    - `CROSS_FUSED_BITS=4653789617189814272` == `CROSS_EXACT_BITS=4653789617189814272` (`1381.25` exact, `CROSS_ULP_DIFF=0`)
    - `NAIVE_F64_BITS=4653784119631675392` (naive IEEE-754 loses `1.0` and `42.5`!)
    - `CROSS_STATUS=1`, `CROSS_LANE_MASK=5` (`1 | 4`), `CROSS_SYNDROME=468536539211628547`.
- **Offline CI caveat (`OBSERVED`):** GitHub Actions runs `spark_arbiter_cross_arch_gate.sh` in offline mode (verifying both `EM_X86_64=62` and `EM_AARCH64=183` ELF emission and `x86-64` execution; ARM64 execution is explicitly marked `NOT ESTABLISHED` without `--live-slurm-spark`).
- **Cluster nodes NOT executed (`OBSERVED` 2026-12-31):**
  - `gpuorangefs-multi-spark-8e54` is `drain` (`NOT ESTABLISHED` for live execution; modeled as asymmetric refusal vector #19).
  - `dl380-dl380-proxmox` (FPGA) is `drain*` (`NOT ESTABLISHED`).

---

## 5. Summary of Lean 4 Axiom Footprint

- Total Wave-2 headline theorems verified in `formal/AxiomReport.lean`: **59** (`26 + 14 + 9 + 10`), total report lines: **940**.
- Non-standard axioms on Wave-2 theorems: **0**.
- `sorryAx` occurrences across entire `formal/AxiomReport.lean`: **0**.
- `native_decide` occurrences in Wave-2 `.lean` files: **0** (all finite checks use pure-kernel `decide +kernel`).
- Local execution note: `lake env lean --threads=1 AxiomReport.lean` succeeded (`DIRECT_AR_RC=0`) because `superset-host.service` caps `pids.max=4096`; `scripts/ci/lean_axiom_report.sh` runs unchanged on CI runners.
