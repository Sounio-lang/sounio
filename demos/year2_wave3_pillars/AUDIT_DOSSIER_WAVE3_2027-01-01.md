# Year-2 Wave-3 Audit Dossier (Pillars IX + X + XI + XII)

**Date:** `2027-01-01`
**Branch:** `feat/year2-wave3-triroot-metrology-nma-garden` (base: `origin/main@717985a1f7`)
**Compiler (`MEASURED`):** `./bin/souc --version` → `3.0.0 (madaros 98e115d1)` (`Madaros v0.80.0`)
**Epistemic Discipline:** Per [`FOUNDER_INTENT.md`](../../FOUNDER_INTENT.md), every claim below is labeled `MEASURED`, `DERIVED`, `OBSERVED`, or `NOT ESTABLISHED`.

---

## 1. Pillar IX — Tri-Root Cross-ISA Thompson Triangle (`Root-A ⇄ Root-B ⇄ Root-C`)

- **Lean 4 (pure kernel):** [`formal/SCTriRootCrossISATrust.lean`](../../formal/SCTriRootCrossISATrust.lean) — **8** headline theorems (`0` non-standard axioms, `0` `sorryAx`, `0` `native_decide`).
- **Sounio auditor:** [`demos/year2_wave3_pillars/tri_root_cross_isa_auditor.sio`](tri_root_cross_isa_auditor.sio)
- **C++23 oracle:** [`tests/oracles/tri_root/tri_root_cross_isa_twin.cpp`](../../tests/oracles/tri_root/tri_root_cross_isa_twin.cpp)
- **Bootstrap upgrade:** [`bootstrap/model/root_c_seed_gate.sh`](../../bootstrap/model/root_c_seed_gate.sh) (adds `qemu-aarch64` runner on `Linux x86_64` and native `linux-aarch64` execution on `Linux aarch64`).
- **Gate:** [`scripts/ci/tri_root_cross_isa_trust_gate.sh`](../../scripts/ci/tri_root_cross_isa_trust_gate.sh)
- **Evidence (`MEASURED`):**
  - Byte-for-byte parity Sounio == C++23 oracle across all **9** real committed listings and 3 raw ELF binaries:
    - `SEED_A_LEN=271`, `SEED_A_EMACHINE=62`, `SEED_A_SHA256_U32=2829897675` (`0xa8accfcb`)
    - `SEED_B_LEN=283`, `SEED_B_EMACHINE=62`, `SEED_B_SHA256_U32=3159754753` (`0xbc560801`)
    - `SEED_C_LEN=340`, `SEED_C_EMACHINE=183`, `SEED_C_SHA256_U32=4063520146` (`0xf2346592`)
    - `TRIANGLE_A_EQ=1`, `TRIANGLE_B_EQ=1`, `TRIANGLE_C_EQ=1`
    - `UPPERCASE_HEX_REFUSED=1`, `OCT_400_REFUSED=1`, `MIDGROUP_COLON_REFUSED=1`
    - `VOTE_2OF3_MASKS=1,2,4`, `DUAL_X86_COLLUSION_REFUSED=1`
  - Full `3×3` cross-assembly round-trip (`seed-a` / `seed-b` on native `x86-64` → `seed-c` → `qemu-aarch64 seed-c` → re-assembles `seed-a`, `seed-b`, `seed-c` bit-identically): `TRI_ROOT_QEMU_AARCH64_LOOP=PASS`.
  - `ROOT_C_FUZZ_N=200 bash bootstrap/model/root_c_seed_gate.sh`: `ROOT_C_SEED_GATE=PASS` (including `[aarch64run]` and `[qemu-aarch64]` across all 256 byte values and `cross-c-assembles-a/b`).
- **`NOT ESTABLISHED` (`OBSERVED` 2027-01-01):** Live execution of `seed-c` on physical Grace-Blackwell GB10 `gpuorangefs-multi-spark-3c59` returned `LIVE_ARM64_SILICON=NOT_ESTABLISHED_NODE_UNAVAILABLE` because the node is in Slurm state `mix-` (running job `64545`); `gpuorangefs-multi-spark-8e54` is `drain`. `--live-slurm-spark` fails cleanly without leaving queued jobs.

---

## 2. Pillar X — Hostile-Reviewer Metrological Compilation Arena

- **Lean 4 (pure kernel):** [`formal/SCMetrologicalCompilationArena.lean`](../../formal/SCMetrologicalCompilationArena.lean) — **6** headline theorems (`0` non-standard axioms, `0` `sorryAx`, `0` `native_decide`).
- **Authority module:** [`demos/year2_wave3_pillars/metrology_authority.sio`](metrology_authority.sio)
- **Arena driver:** [`demos/year2_wave3_pillars/metrological_compilation_arena.sio`](metrological_compilation_arena.sio)
- **Staged compile-fail controls:** [`compile_fail/year2_metrology_unaudited_collapse.sio`](compile_fail/year2_metrology_unaudited_collapse.sio) (`error[E009]`) and [`compile_fail/year2_metrology_forge_private_budget.sio`](compile_fail/year2_metrology_forge_private_budget.sio) (`error[E176]`).
- **C++23 oracle:** [`tests/oracles/metrology/metrological_compilation_arena_twin.cpp`](../../tests/oracles/metrology/metrological_compilation_arena_twin.cpp)
- **Gate:** [`scripts/ci/metrological_compilation_arena_gate.sh`](../../scripts/ci/metrological_compilation_arena_gate.sh)
- **Evidence (`MEASURED`):**
  - `PBPK_POINT_EST=1000`, `PBPK_VAR_OMITTED=12500`, `PBPK_COV_CROSS=9600`, `PBPK_VAR_FULL=22100`, `PBPK_MARGIN_SQ=15625`
  - `OMITTED_ACCEPTS=1`, `SOUNIO_ACCEPTS=0`, `GATE_FLIPPED_BY_COVARIANCE=1`
  - `SELF_DIFF_VAR=0`, `IND_DIFF_VAR=200`, `INTERVAL_SELF_HALF_WIDTH=20`
  - `GUM1_STATIONARY_VAR=0`, `EXACT_STATIONARY_VAR=1250`
  - `ALIASED_SEED_VAR=0`, `ALIASED_COLLAPSES=1`
- **`NOT ESTABLISHED`:** Universal priority claim over all refinement/effect systems; clinical dosing recommendations.

---

## 3. Pillar XI — Associators for Evidence Synthesis (NMA) + Anti-Hype Self-Falsifier

- **Lean 4 (pure kernel):** [`formal/SCAssociatorEvidenceSynthesis.lean`](../../formal/SCAssociatorEvidenceSynthesis.lean) — **5** headline theorems (`0` non-standard axioms, `0` `sorryAx`, `0` `native_decide`, pure constructive `constellation4_parenthesization_rupture`).
- **Sounio benchmark:** [`tools/nma_associator/nma_associator_benchmark.sio`](../../tools/nma_associator/nma_associator_benchmark.sio)
- **C++23 oracle:** [`tests/oracles/nma_associator/nma_associator_twin.cpp`](../../tests/oracles/nma_associator/nma_associator_twin.cpp)
- **Gate:** [`scripts/ci/nma_associator_benchmark_gate.sh`](../../scripts/ci/nma_associator_benchmark_gate.sh)
- **Evidence (`MEASURED`):**
  - `FANO_NONASSOC_TRIPLES=168`, `FANO_ASSOC_TRIPLES=175`
  - `R0_BUCHER=0 R0_ASSOC=0` (16 consistent networks)
  - `R1_BUCHER=16 R1_ASSOC=0` (`ASSOC_LOSES_HONESTLY=1`: coplanar quaternionic loop inconsistency where Bucher strictly beats the octonion associator!)
  - `R2_BUCHER=0 R2_ASSOC=16` (`ASSOC_DETECTS_DESIGN_PARENTHESIZATION=1`: balanced non-coplanar Fano triad)
  - `R3_RUPTURE_SEPARATED=16` (16/16 Constellation-4 identical-multiset trajectories separated)
- **`NOT ESTABLISHED`:** Empirical superiority on real clinical NMA datasets (benchmark is synthetic per the seed's first executable bridge).

---

## 4. Pillar XII — Garden Weather Radar & Anti-Overclaim Promotion Ledger

- **Lean 4 (pure kernel):** [`formal/SCGardenPromotionLattice.lean`](../../formal/SCGardenPromotionLattice.lean) — **5** headline theorems (`0` non-standard axioms, `0` `sorryAx`, `0` `native_decide`).
- **Sounio radar:** [`tools/garden/garden_weather_radar.sio`](../../tools/garden/garden_weather_radar.sio)
- **C++23 oracle:** [`tests/oracles/garden/garden_weather_radar_twin.cpp`](../../tests/oracles/garden/garden_weather_radar_twin.cpp)
- **Gate:** [`scripts/ci/garden_weather_radar_gate.sh`](../../scripts/ci/garden_weather_radar_gate.sh)
- **Evidence (`MEASURED`):**
  - `GARDEN_SEEDS_SCANNED=37`, `GARDEN_TOPIC_IDS_OK=37`, `GARDEN_TOTAL_BYTES=310925`
  - `PROTECTED_PHILOSOPHY_SEEDS=1`, `CLINICAL_BOUNDARY_SEEDS=2`, `TECHNICAL_SEEDS=34`
  - `CATALOG_SHA256_HI_U32=3311507551`, `CATALOG_SHA256_LO_U32=3701587174`
  - `OVERCLAIM_MUTATIONS_REFUSED=6`, `POSITIVE_CLAIM_READY=5`
- **`NOT ESTABLISHED`:** Automated promotion of any Garden seed file; zero files under `docs/internal/garden/seeds/` or `docs/governance/topic-registry.v1.json` were mutated.

---

## 5. Summary of Lean 4 Axiom Footprint

- Total Wave-3 headline theorems verified in `formal/AxiomReport.lean`: **24** (`8 + 6 + 5 + 5`).
- Non-standard axioms on Wave-3 theorems: **0** (not even `Classical.choice`!).
- `sorryAx` occurrences across entire `formal/AxiomReport.lean`: **0**.
- `native_decide` occurrences in Wave-3 `.lean` files: **0**.
