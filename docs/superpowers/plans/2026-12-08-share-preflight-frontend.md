# Share Compile Preflight with the Front-Half Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make one native compile parse each module once and run the authoritative multi-module typecheck once by handing the preflight AST/session to the native front-half without changing rejection diagnostics or backend gates.

**Architecture:** `module_frontend.sio` will own a compile-scoped preflight session: it loads the ordered closure into a module-global canonical `Program[256]` handoff (the self-hosted ABI cannot safely return the large array through a caller frame) while accumulating the global initializer table, exposes the existing module-frontend specialization/check logic as the one checker, and keeps the session alive through lowering. `main.sio` will retain the established diagnostic wrapper and publish the handoff into both native compile paths; the consumer will skip duplicate loads/checks but retain identity, main-entry, IR, hard-error, arena, target, and codegen checks.

**Tech Stack:** Self-hosted Sounio/Madaros, shell CI gate, Slurm sbatch measurement, Git signed commit and GitHub PR.

**Spec:** `/var/lib/cephfs-slurm/training/claude/share-preflight/RECEIPT.md` (design note frozen before coding)

## Global Constraints

- `self-hosted/` is gen2 input: next train only; never merge directly; one merge lane.
- Every previously rejected program remains rejected with the same exit code and diagnostic text; preserve `native-v2-compile failed: visibility preflight` and `note: preflight covers module-closure parsing`.
- Keep the union of preflight-only and front-half-only checks.
- Reset durable overflow/global state once at the outer compile boundary and retain required state through lowering; do not reset between preflight and consumer.
- Predictions S1, S2, S3 and the falsifier are frozen before measuring and never edited.
- Slurm only for A/B; exclude `dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox`; no `--nodelist`; private `mktemp` sbatch files; commit inside job; SHA tarball fallback when git is unavailable.
- Commit with `git commit -s` under Demetrios Chiuratto Agourakis; no AI attribution; add one `changelog.d` fragment.
- Publish one PR whose body includes `For the next train (single merge lane): do not merge directly`.

## Review Focus

- Generic multi-module monomorphization must hand the exact specialized lowering list forward without a second checker.
- Implicit f128/f128-format imports must be included in the shared closure and parsed once.
- Global initializer accumulation must survive through BSS seeding while parser overflow flags remain sticky for this compile only.
- A visibility/type/parse refusal must preserve the old stdout/stderr strings and exit code.
- Single-module and no-import paths must not inherit shared state from an earlier compile.

### Task 1: Regression gate and frozen artifacts

**Files:**
- Create: `scripts/ci/share_preflight_frontend_gate.sh`
- Create: `docs/superpowers/plans/2026-12-08-share-preflight-frontend.md`
- Modify later: `/var/lib/cephfs-slurm/training/claude/share-preflight/RECEIPT.md`

**Interfaces:**
- Produces the red/green gate requiring `compiler_visibility_preflight_with_handoff`, `module_frontend_compile_imported_to_file_for_target_with_preflight`, `share-preflight: parsed_modules=`, and `share-preflight: typecheck_count=1`.

- [x] Write the gate first.
- [x] Run it and observe failure because the handoff does not yet exist.

### Task 2: Shared AST closure/session producer

**Files:**
- Modify: `self-hosted/compiler/module_frontend.sio` around the closure walker and compile-global begin/end helpers.
- Modify: `self-hosted/compiler/main.sio` around `compiler_visibility_preflight`.

**Interfaces:**
- Produces `module_frontend_collect_ast_closure_programs_into(main_path: string, out: &! ModuleClosure) -> bool`, which parses each closure module once into the module-global canonical handoff array, records implicit f128 helper modules, and leaves the global initializer side table open for the consumer.
- Produces `module_frontend_preflight_session_end()` for standalone check/failure cleanup.
- Produces `module_frontend_preflight_prepare_programs(programs: &! [Program; 256], count: i64, specialized_out: &! Option<Box<ItemList>) -> i64`, which runs the existing specializer/check union once and supplies the specialized lowering list.
- Produces `compiler_visibility_preflight_with_handoff(source_path: string) -> bool`; the existing boolean wrapper uses it and closes the session, while native consumers read the published module-global handoff until the compile-end barrier.

- [ ] Add a failing source-level/runtime assertion for the shared producer through Task 1’s gate.
- [ ] Implement the one-load closure walk, reset-before-load/retain-through-lower lifetime, implicit helper handling, and exact diagnostic checks.
- [ ] Run `./bin/souc check self-hosted/compiler/module_frontend.sio` and `./bin/souc check self-hosted/compiler/main.sio`.

### Task 3: Front-half consumer and native path wiring

**Files:**
- Modify: `self-hosted/compiler/module_frontend.sio` around `module_frontend_compile_imported_to_file_for_target` and the imported compile implementation.
- Modify: `self-hosted/compiler/main.sio` at the native-v2 bridge and `compile_with_target_options` preflight call.

**Interfaces:**
- Produces `module_frontend_compile_imported_to_file_for_target_with_preflight(main_path: string, output_path: string, optimize: bool, requested_target: string, explicit_target: bool) -> i32`; the consumer reads the published module-global handoff when active and preserves a legacy isolated path otherwise.
- The consumer skips duplicate parsing, `module_frontend_specialized_prepare`, and `check_modules_verdict_boot4`, but keeps private identity, lowerer registration, main-entry, lower hard-error/arena, IR, target, optimization, and codegen gates.
- The native-v2 bridge and positional compile path both pass the same handoff; failure paths close the session exactly once.

- [ ] Add the consumer receipt markers and one-typecheck assertion.
- [ ] Implement shared and legacy entry brackets without resetting AST/global-init/type state between producer and consumer.
- [ ] Run the Task 1 gate and the focused multimodule visibility/generic/global-init checks.

### Task 4: Repository hygiene and local verification

**Files:**
- Create: one `changelog.d/*.performance.md` fragment.
- Modify: receipt only outside the repository for design and measured evidence.

- [ ] Run the exact changed-file Sounio checks and the requested CI regression gate.
- [ ] Run the relevant run-pass/compile-fail differential locally as a smoke check; label local evidence separately from Slurm.
- [ ] Add receipt SHA-256 only after the final receipt is complete.
- [ ] Commit all repository changes with `git commit -s`; verify identity and no AI attribution.

### Task 5: Slurm A/B and gen2 classification

**Files:**
- Create private temporary sbatch scripts only; do not add fixed-name job files to the repository.
- Append measured evidence to `/var/lib/cephfs-slurm/training/claude/share-preflight/RECEIPT.md`.

- [ ] Run same-node-class main/branch gen1 self-compile with L2b marks and corpus differential.
- [ ] Run `scripts/slurm/gen2.sbatch.in` with QOS `selfcompile` for classification evidence.
- [ ] Stop and record a falsifier anomaly if any verdict, diagnostic, exit code, or output byte differs.
- [ ] Verify S1/S2/S3 from Slurm output, write `RECEIPT.sha256`, and read both files back.

### Task 6: PR handoff

- [ ] Create exactly one PR from `perf/share-preflight-frontend` with the required body text and complete design note.
- [ ] Verify hosted PR head, commit signature/author, changelog, receipt hashes, and CI/Slurm evidence.
- [ ] Do not merge; final output ends with the exact required sentinel.
