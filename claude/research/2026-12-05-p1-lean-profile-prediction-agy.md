# P1 Prediction: Sounio Lean Corpus Profile Under Independent Kernels (AGY)

Registered: `2026-12-05T21:53:13Z` (`2026-12-05T18:53:13-03:00`), BEFORE any export, build, or kernel check of `formal/`.
Target commit (`origin/main`): `6922263a096ff4387ee83646c3ed2e825e51c9fc`
Target Lean toolchain: `leanprover/lean4:v4.33.0` (`Lean (version 4.33.0, x86_64-unknown-linux-gnu, commit d8b18978322de05a8f3dba51ef03cf5461676c17, Release)`), staged on CephFS at `/var/lib/cephfs-slurm/training/claude/n01-lean-4.33.0/lean-4.33.0-linux` (worker `/orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux`).

## Refined Model

Static inspection of `formal/` (`lakefile.lean`, `lean-toolchain`, `lake-manifest.json` across all subpackages) refines the brief's base model ("small number of libraries, computation-heavy seed proofs; kernel replay costs much less than elaboration; stage-1 elaboration ~39 min, 45 GiB"):

1. **Three Lake packages, 177 `lean_lib` targets across ~465 `.lean` files:**
   - `formal/` (`sounio-formal`, `leanprover/lean4:v4.33.0`, Mathlib-free): **5 `lean_lib`s** (`Sounio`, `Bootstrap`, `BootstrapSeeds`, `BootstrapSporosStage1`, `BootstrapSporosVm`), ~138 reachable modules. Five modules in `Bootstrap` (`Bootstrap.SporosCheckDiff`, `Bootstrap.TMRBurstCheck`, `Sporos.AsmMain`, `Sporos.Examples`, `Sporos.Main`) define top-level `_root_.main`, requiring conflict-free environment partitioning across `importModules` batches rather than a single monolithic `importModules` call.
   - `formal/lean4/` (`SounioFormal`, `leanprover/lean4:v4.33.0`, Mathlib-free): **171 `lean_lib`s** (both `@[default_target]` and non-default heavy targets such as `SounioSatG529`, `SounioDeGreyUnitDistance`, `SounioDeGreyChi5Real`, `SounioSedenionAutomorphism`, `SounioSedenionFano`, plus multi-module `SounioModuleWTReview` and `Det`), spanning 176 reachable modules. (107 `.lean` files in `formal/lean4/` and 10 in `formal/` sit outside `lean_lib` targets as `AxiomReport.lean`, `lean_exe` drivers, or standalone files.)
   - `formal/omega_mathlib/` (`omega_mathlib`, **1 `lean_lib`** `OmegaMathlib`, 6 modules): pinned to `leanprover/lean4:v4.29.0-rc2` with an unpinned git dependency on `mathlib4` and no `lake-manifest.json`. Under offline Lean `v4.33.0` on unmodified `origin/main`, `formal/omega_mathlib/` is predicted to fail / be toolchain-incompatible (this will be probed, documented, and recorded as a result without modifying repository files).
2. **Kernel replay vs elaboration cost:**
   - `BootstrapSporosStage1` elaboration (~38-39 min, ~45.2 GiB MaxRSS in prior N-01 Slurm 34252) is dominated by tactic/omega/simp elaboration, while `formal/lean4` heavy certificates (`SounioSatG529`, `SounioDeGreyUnitDistance`) use `native_decide` (`nativeEqTrue` compiler-trust axioms in Lean v4.33.0, zero kernel reduction cost at replay).
   - By contrast, `BootstrapSeeds` (`Bootstrap.SeedA`, `Bootstrap.SeedB`, `Bootstrap.SeedUniBridge`) uses `decide +kernel` over 34 loop-head states x 256 byte transitions and 48-bit `Nat` literals (`sp = 0x7ffffffde000`), dominating pure kernel replay time.
   - Overall replay across all 176 Lean `v4.33.0` libraries will cost much less wall time (<10-15 min per kernel) and memory (<20 GiB RSS) than elaboration.

## Predictions (Registered Prior to Any Export or Check)

- **P1.1 (Acceptance & Agreement):** Every exported declaration from all Lean `v4.33.0` libraries under `formal/` (`formal/` + `formal/lean4/`) is accepted by `k1` (official Lean `v4.33.0` kernel by replay), `k2` (`nanoda` v0.4.33), and `k3` (`lean4lean` v4.33.0), with zero disagreements. Any disagreement (including `lean4lean` default `FuelConfig` `.deterministicTimeout`) is logged as an **ANOMALY** with the exact declaration name before deciding which instrument or artifact is at fault.
- **P1.2 (Axiom Closure):** The axiom closure of `SporosX1.stage1_oracle_exists_target`, `SporosX1.stage1_final_target`, `SporosX1.stage1_final_exit2_target`, `Sporos.Labels.labels_sound`, and `Sporos.Labels.measured_sound` is **exactly** `[propext, Classical.choice, Quot.sound]` in all three kernels (`k1`, `k2`, `k3`).
  - *Falsifier:* If any of the 5 theorems is missing, depends on `sorryAx` / `Lean.ofReduceBool` / a custom axiom, or uses a strict subset (for instance if constructive `labels_sound` / `measured_sound` omit `Classical.choice`), strict equality fails (both exact equality and subset inclusion `⊆ {propext, Classical.choice, Quot.sound}` will be recorded across `k1`, `k2`, `k3`).
- **P1.3 (Relative Wall Time):** On single-threaded serial replay of the identical `.ndjson` export shards, `k3` wall time is within `1.2x-2x` of `k1`, and `k2` wall time is within `0.5x-2x` of `k1`. (Multi-threaded `k2` with `num_threads=4` and `leanchecker` `.olean` replay will also be measured for completeness.)
  - *Falsifier:* Ratio `k3/k1` outside `[1.2, 2.0]` or `k2/k1` outside `[0.5, 2.0]`.
- **P1.4 (Memory Ceiling):** Peak memory (`MaxRSS`) of every kernel check (`k1`, `k2`, `k3`) is `<= 96 GiB` (`<= 100663296 KiB`).
  - *Falsifier:* Any kernel check exceeds `96 GiB` RSS or terminates with OOM.
- **P1.5 (Nat Literal Acceleration Requirement):** `Nat` literal acceleration is required: disabling it makes at least one seed proof exceed the time limit (`nanoda` with `"nat_extension": false` rejects `natVal` literals outright at parse time; `lean4lean` with `reduceNat` disabled and raised fuel exceeds a `120s` per-theorem wall-clock limit on seed proofs such as `X86Min.SeedA.load_eq`, `X86Min.SeedA.iter_false_none`, `X86Min.SeedB.load_eq`, `X86Min.SeedB.iter_false_0`). Exact declaration names and timings will be recorded.
  - *Falsifier:* Every tested seed proof completes under `120s` without `Nat` literal acceleration.
