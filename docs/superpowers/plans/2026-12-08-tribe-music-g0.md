# TRIBE Music G0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build the G0 synthetic residual-fingerprinting simulator and analysis in Sounio, an independent C++23 twin, and the Slurm smoke/full execution and receipt path.

**Architecture:** Each language owns a complete implementation of the generator, cross-fitted estimators, FC/I_diff analysis, observable E_L correction model, and canonical TSV output. Both implementations use the same explicit scalar algorithm, xoshiro256**, seed hash, row-major indexing, and summation order; they do not exchange generated data. A Slurm array runs one cell per task, with smoke and full scripts validating both languages and preserving node-local scratch plus CephFS artifacts.

**Tech Stack:** Sounio Madaros via `./bin/souc`, Sounio native math intrinsics and fixed global flat buffers, C++23 with `g++`, POSIX/Slurm shell, no Python/Rust/Julia.

**Spec:** User-provided TRIBE music demo Station G0 brief in the task conversation.

## Global Constraints

- 5 subjects, 6 runs, 400 post-dummy TR samples per run, 4 repeated 100-sample phases, 10 clips per phase, 7 equal parcel networks.
- Grid: `r={0.1,0.3,0.5}`, `a_i={0,0.5,1}`, `R={0.5,1,2}`, `rho={0.3,0.6}`, 54 cells, 200 replicates; cell 31 is the documented P=200 witness and all other cells use P=100.
- Seed is a hash of `(r_index, ai_index, R_index, rho_index, P, replicate)`; the derivation and stream tags are written in the README and job header.
- E_L and E_O regressors are built exactly from the prescribed 4-rep/other-subject averages; OLS beta is estimated on the opposite half and applied to the target half.
- The output uses one canonical numeric row order and 15-significant-digit scientific values so the twin comparator checks relative agreement at `1e-9` without silently loosening the gate.
- Slurm uses `cpu-hpc`, QOS `normal`, an explicit memory/time limit within 96G, the prescribed exclusions, no `--nodelist`, detached commit checkout, node-local `/tmp`, and `/orangefs/training` artifacts.
- Commits use Demetrios's configured identity and `git commit -s`; no AI attribution, PR, or issue.

## Review Focus

- Sounio global flat buffers at P=200 must compile, index, and mutate without aliasing; the P=200 smoke cell pins this.
- xoshiro signed-wrap operations and normal/HRF math must consume the same stream and operation order in both languages; a seed/vector self-check and smoke comparator pin this.
- The first 10 dummy volumes must not enter the 400-sample estimands; the 4×100 phase layout and repeated evoked signal pin this.
- Cross-fitting must use the opposite half for every estimator and avoid data leakage; the code records train/apply halves and a small deterministic estimator witness.
- Empty/near-constant FC edges and zero idiosyncratic evoked amplitude must remain finite; the `a_i=0` cell and finite-row gate pin this.

### Task 1: Protocol, deterministic primitives, and source layout

**Files:**
- Create: `research/tribe-music-g0/README.md`
- Create: `research/tribe-music-g0/g0_twin.cpp`
- Create: `research/tribe-music-g0/g0_sounio.sio`
- Create: `research/tribe-music-g0/Makefile`

**Interfaces:**
- Both executables accept `G0_CELL` and `G0_REPS` environment variables, emit canonical `G0META`, `G0ROW`, and `G0SUMMARY` TSV records, and return nonzero on invalid configuration or nonfinite output.
- C++ additionally accepts `--compare <sounio.tsv> <cpp.tsv>` and reports the maximum absolute/relative metric disagreement.

- [ ] Implement and document the cell ordering, P=200 witness, seed hash, xoshiro state expansion, stream tags, indexing, floating-point order, and output schema.
- [ ] Add the Sounio generator and analysis using native math intrinsics plus global flat buffers; do not use the known-broken fMRI local math helpers.
- [ ] Add the independent C++23 implementation with matching formulas and explicit left-to-right loops.
- [ ] Add a Makefile with `cpp`, `sounio-check`, and `sounio-run` targets.
- [ ] Run `./bin/souc check research/tribe-music-g0/g0_sounio.sio` after every Sounio edit and compile the C++ twin with `g++ -std=c++23`.

### Task 2: Smoke execution and discriminating parity gates

**Files:**
- Create: `research/tribe-music-g0/smoke.sbatch`
- Create: `research/tribe-music-g0/compare_smoke.cpp`

**Interfaces:**
- Smoke array maps two tasks to cell 0 (P=100) and cell 31 (P=200), five replicates each, and runs both languages with the same environment.
- The comparator reads both canonical TSV files, checks row identity, seed identity, finite values, and `max_rel <= 1e-9`; any failure is classified in the log.

- [ ] Add the self-contained detached-checkout smoke job with the exact commit hash placeholder, CA-bundle marker handling, node-local build/run, CephFS output, and prescribed Slurm resources.
- [ ] Run `sbatch --test-only` before submission, submit through `cat smoke.sbatch /etc/ssl/certs/ca-certificates.crt | sbatch -`, and record JobID/node/partition/QOS/wall/MaxRSS with `sacct`.
- [ ] Compare both smoke cells and estimate full-grid wall time from measured per-replicate and per-cell timings before full submission.

### Task 3: Full-grid execution, correction validation, and receipt

**Files:**
- Create: `research/tribe-music-g0/full.sbatch`
- Create: `research/tribe-music-g0/summarize.cpp`

**Interfaces:**
- Full array maps task IDs 0–53 to the documented 54 cells, is throttled to at most 16, and writes one paired language output per cell.
- `summarize.cpp` consumes completed `G0ROW` files, computes median/IQR bias versus both truths for every estimator and cell, fits the pre-registered correction on even-indexed cells using only `R_obs` and `I_L`, validates on odd-indexed cells, reports network rows, and writes `RECEIPT.md` plus SHA-256 manifests.

- [ ] Add the pre-registered correction in the README/job header before looking at E_L results: `truth_hat = b0 + b1*I_L + b2*R_obs`, with `R_obs` derived from split-repetition reliability and no synthetic-only predictor.
- [ ] Add the full detached-checkout array job, including commit verification, artifact paths, and a final status marker for each cell.
- [ ] After smoke passes, submit the full array, record its step name as `r-full`, and do not touch any other lane's jobs.
- [ ] Run the summarizer only after cell outputs exist; preserve failures/anomalies as classified records rather than dismissing them.
- [ ] Fill the CephFS `RECEIPT.md` with commits, Slurm evidence, predictions and held/failed status, per-cell tables, correction error, agreement, and SHA-256 values; verify the final sentinel line is exactly `DONE, READY` when the full grid is submitted and running.

### Verification sequence

- [ ] Check Sounio source and lint it; compile and run the C++ twin locally on a one-cell one-replicate control.
- [ ] Compile/run both languages on the two-cell smoke, compare all rows, and record the measured timing.
- [ ] Submit the full array only after smoke parity and prediction header are present.
- [ ] Read only the authorized jobs with `sacct -j <id> -o JobID%22,JobName%120,Elapsed,MaxRSS,State,ExitCode < /dev/null` and verify output checksums.
