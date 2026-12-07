# L10-S2 Receipt: Streaming LRAT Proof Checker in Sounio (AGY)

Date: 2026-12-07
Branch: `wip/l10-lrat-agy`
CephFS output directory: `/var/lib/cephfs-slurm/training/claude/l10-lrat-agy/` (worker view: `/orangefs/training/claude/l10-lrat-agy/`)
Job output directory: `/var/lib/cephfs-slurm/training/claude/l10-lrat-agy/job-36059/`

---

## 1. Commits & Provenance

| Role | Commit SHA | Subject / Notes |
|---|---|---|
| Baseline tree | `6c5a6764547a3a2503d47e64e383496e9efa14ee` | `origin/main` at branch creation |
| Pre-measurement prediction | `91f3d30d2dcf925a12fc635b299de4b960d3a0a5` | `claude/research/2026-12-07-lrat-streaming-prediction-agy.md` (sha256 `ee041a2aa86b05f515e6406243ee34ad612e3dcc92cf7ec6a131e79b86673630`, verified inside job 36059) |
| Code under test (`CODE_COMMIT`) | `c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e` | Sounio streaming LRAT checker (`stdlib/theorem/lrat_streaming.sio`, `tools/lrat/lrat_stream_check.sio`, `tools/lrat/l1_baseline_probe.sio`, `tests/run-pass/lrat_streaming_checker.sio`), C++23 twin (`tools/lrat/lrat_twin.cpp`), adder miter generator (`tools/lrat/gen_adder_miter.cpp`), mutation harness (`tools/lrat/lrat_mutate_harness.cpp`), `rusage_exec` (`tools/lrat/rusage_exec.cpp`), scale analyzer (`tools/lrat/lrat_scale_report.cpp`); `stdlib/theorem/lrat.sio` left unmodified |
| Slurm job file (`SBATCH_COMMIT`) | `3463c1e4e722f40b51649c8b46f153bc84c5b1c5` | `claude/research/jobs/l10_lrat_streaming_agy.sbatch` |

---

## 2. Tool Versions, Upstream Pins, and Binary SHA-256 Digests

| Tool | Source / Version | Upstream Commit / Notes | Binary SHA-256 |
|---|---|---|---|
| Sounio compiler (`./bin/souc`) | Committed Linux x86-64 Madaros prebuilt `3.0.0 (madaros 12ab9096)` / `Madaros v0.80.0` (`bin/madaros-linux-x86_64`) | Materialized on worker from `c45ea5b225ed` | `b1f4d8f038624c5276eedc249297c316533fe535950ef488df60a1fecbfda870` |
| C++23 compiler (on `t560`) | `g++ (Debian 14.2.0-19) 14.2.0` | `-std=c++23 -O3 -Wall -Wextra -Werror -pedantic -static` (worker node lacked `g++ -std=c++23`, so sha256-verified static `t560` binaries compiled from `c45ea5b225ed` ran on worker) | — |
| CaDiCaL (proof producer only) | `https://github.com/arminbiere/cadical.git` tag `rel-3.1.0` (`3.1.0`) | `6b3d70b9ce00ecbce3f829bab76d185f0e92618c` (built static on `t560`) | `e4b27182b8cc777f55c96586bc4bbc8e300a3cee5391a4a1199a79aab60f6d2d` |
| `cake_lpr` (3rd verified checker) | `https://github.com/tanyongkiam/cake_lpr.git` tag `cake_lpr/v1.0.0` | `033aad53d1733bd4b8ca41cf6f1b5fb5d84f8de2` (built static on `t560`; upstream `cake_lpr.sha256` passed) | `b15692611b9bc47527a65cee848608f02a25d4d07e91f1243d4efabc687e7d9f` |
| `lrat_stream_check` (Sounio CLI) | Compiled on worker from `tools/lrat/lrat_stream_check.sio` | `c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e` | `cdaff2b5f38cd8e6ec3d023724f44810dfa783c75e34abc8014fd09295edf067` |
| `l1_baseline_probe` (Sounio) | Compiled on worker from `tools/lrat/l1_baseline_probe.sio` | `c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e` | `af69cd793d3f0e9beef967ff4bca65971b22020fa86cb920b394af515ebf2c04` |
| `lrat_unit_test` (Sounio) | Compiled on worker from `tests/run-pass/lrat_streaming_checker.sio` | `c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e` | `0c930a75aafdda729dfaddd0d26badfdfa7dc20210b90da36949bb114bc763d5` |
| `lrat_twin` (C++23 twin) | `tools/lrat/lrat_twin.cpp` | `c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e` | `67bb568723d6456765ccb6140cbbedafd38fea32142911e6e41efd7c8a6e5862` |
| `gen_adder_miter` (C++23) | `tools/lrat/gen_adder_miter.cpp` | `c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e` | `d50b5759fb506ed395052bcb9c0313d93f0002732cc4643a3b8f2d042f3f0903` |
| `lrat_mutate_harness` (C++23) | `tools/lrat/lrat_mutate_harness.cpp` | `c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e` | `5500eb2b0608eecddc0b79c8745c1bb1a76768656b14dc953a2512f9e4c6acf8` |
| `rusage_exec` (C++23) | `tools/lrat/rusage_exec.cpp` | `c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e` | `5b63c67789c69db5837aa537eb9f6bbe7574d246d46e4e870ddeb76c5afbd885` |
| `lrat_scale_report` (C++23) | `tools/lrat/lrat_scale_report.cpp` | `c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e` | `98cc50c5ca5b9b2b4b89525c17aa5e8e9c1fa4eaa652e2ac275241e80b1a7e34` |

---

## 3. Slurm Execution Summary

| Field | Value |
|---|---|
| Slurm Job ID | `36059` |
| Worker Node | `dl380-dl380-proxmox` (scheduler-selected; no `--nodelist`) |
| Partition / QOS | `cpu-hpc` / `normal` (`--exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox`) |
| Allocation | 8 CPUs, `64G` (`65536` MiB) |
| Start / End (UTC) | `2026-12-07T15:53:23Z` / `2026-12-07T15:56:09Z` |
| Job Elapsed / State / ExitCode | `00:02:46` / `COMPLETED` / `0:0` (`r-final-rc0`) |
| Submission command | `cat claude/research/jobs/l10_lrat_streaming_agy.sbatch /etc/ssl/certs/ca-certificates.crt \| /usr/local/bin/sbatch -` (after `--test-only` job `36058`) |

Selected `sacct` steps (`r-...`):
- `36059.0 r-node-dl380-dl380-proxmox_-cpus8` (`COMPLETED 0:0`)
- `36059.1 r-commit-c45ea5b225ed` (`COMPLETED 0:0`)
- `36059.2 r-madaros-b1f4d8f03862` (`COMPLETED 0:0`)
- `36059.3 r-sounio-unittest` + `36059.4 r-unittest-PASS` (`lrat_streaming_checker: PASS`, `COMPLETED 0:0`)
- `36059.5 r-gen-selftest` (`gen_adder_miter selftest PASS (w=4: 512 vecs, w=8: 131072 vecs)`, `COMPLETED 0:0`)
- `36059.6 r-l1-w4-baseline` (`ExitCode 1:0`, expected L1 capacity failure) + `36059.7 r-l1-w4-capfail-ok` (`COMPLETED 0:0`)
- `36059.8,13,18,23,28,33 r-solve-w{4,8,12,16,24,32}` (`ExitCode 20:0` — standard SAT solver exit code `20 = UNSAT`)
- `36059.{9,10,11}` (`w=4`), `{14,15,16}` (`w=8`), `{19,20,21}` (`w=12`), `{24,25,26}` (`w=16`), `{29,30,31}` (`w=24`), `{34,35,36}` (`w=32`) — `r-sounio-w*`, `r-twin-w*`, `r-cakelpr-w*` all `COMPLETED 0:0` (`r-w*-s0-t0-c0`)
- `36059.38 r-l2-mutations` (`00:00:50`, `COMPLETED 0:0`) + `36059.39 r-l2-rc0-anom0` (`COMPLETED 0:0`)
- `36059.40 r-scale-report` (`COMPLETED 0:0`) + `36059.41 r-final-rc0` (`COMPLETED 0:0`)

---

## 4. CNF & LRAT Artifact Digests and Proof Statistics

Every width $w \in \{4, 8, 12, 16, 24, 32\}$ was solved UNSAT by CaDiCaL 3.1.0 well inside the 2 h budget. Sounio `lrat_stream_check` and C++23 `lrat_twin` reported identical structural proof counters (`cnf_clauses`, `added`, `deleted`, `hints`, `peak_live_clauses`, `peak_live_lits`) at every width:

| $w$ | Vars | CNF Clauses | CNF Bytes | CNF SHA-256 | LRAT Bytes | LRAT SHA-256 | Added | Deleted | Total Hints $H$ | Peak Live Clauses | Peak Live Lits |
|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| 4 | 88 | 251 | 2,672 | `274491ce60194f1e1b6a74bfc7e0273aa5b9e767a9836e0ca4d58acd93f2e8c8` | 9,302 | `6b830cd3ea62f02b0a40c7c7ebab00de6bdcca22a9c4ead7eb600681ce3e7618` | 160 | 32 | 1,607 | 379 | 963 |
| 8 | 270 | 785 | 9,158 | `12aa4aa7d73d54a60df6502b4bbeda60340ccd7ffec6bf161f740d15e07ad4ae` | 22,001 | `529793577ccbab44ed9874314049a08c9c5a6daa492b4d7621d66691db568c73` | 303 | 37 | 3,796 | 1,051 | 2,805 |
| 12 | 612 | 1,799 | 21,952 | `587f527f7b724601a146de7676073c8e8718bafe8a51d73d3b7286db52bc7ff5` | 65,825 | `f01e10eac4e3644e8e35fb03d4253f7a3164ad674349820cee5c9b39680cb527` | 650 | 148 | 10,501 | 2,301 | 6,051 |
| 16 | 1,178 | 3,485 | 44,641 | `2136fc0c267736945bd9e46ea2340be3eebc157a2f49316638d60e36fbc7575b` | 214,763 | `3414572603af47fcdb356e65cfa9486202da65b3c011e747e34deb2751564796` | 1,692 | 354 | 33,933 | 4,823 | 13,214 |
| 24 | 3,238 | 9,641 | 133,012 | `0dbfdf26a4a7bf71140b1e9efa1231572ccad7b80563e8fb59a96fa5ca749603` | 1,868,173 | `be21a6a6cc9270f85351379ed0c31f78272bcd2ef7e1af0a67ff14832149f0f5` | 30,908 | 36,541 | 173,197 | 28,857 | 68,730 |
| 32 | 6,962 | 20,789 | 292,869 | `82e4ae354c914c5fa30e28b636bd79528e1e1c76be55f7ffc2a1c7bbf78a36a0` | 4,825,690 | `d4bb435d7d7ae76c97acbc737f7c72e65008737dc730d65678b2e6c4281d2437` | 74,985 | 89,911 | 421,220 | 69,815 | 163,708 |

---

## 5. Scaling Table (Wall Time & MaxRSS per Width per Checker)

Notes on telemetry:
- **External wall (`ext`)** and **wait4 MaxRSS** come from `rusage_exec` (`steady_clock` around `fork`/`execvp` + `wait4(pid, &st, 0, &ru)`). On Linux, `wait4` `ru_maxrss` reports `0` KiB for ultra-short sub-50 ms runs (`w=4..16` for Sounio/Twin) before kernel RSS accounting updates; Slurm `sacct` step `MaxRSS` is shown alongside it, plus Sounio's tracked live `peak_heap_bytes` (`mmap`/`mremap`).
- **Internal check (`int`)** comes from each checker's internal `CLOCK_MONOTONIC` timer spanning CNF+LRAT streaming check without `fork`/`execve` startup overhead.

| $w$ | $H$ | CaDiCaL ms / MaxRSS (wait4 / sacct) | Sounio ms (ext / int) | Sounio MaxRSS KiB (wait4 / sacct) | Sounio `peak_heap_bytes` | C++23 Twin ms (ext / int) | Twin MaxRSS KiB (wait4 / sacct) | Ratio (int / ext) | `cake_lpr` ms / MaxRSS KiB (wait4 / sacct) | Verdicts (Sounio / Twin / `cake_lpr`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 1,607 | 3.134 / 1,592 / 1,288K | 3.407 / 2.902 | 0 / 1,200K | 148,480 B | 0.914 / 0.322 | 0 / 1,212K | 9.00x / 3.73x | 3.170 / 9,032 / 8,972K | `VERIFIED` / `VERIFIED` / `s VERIFIED UNSAT` |
| 8 | 3,796 | 5.488 / 1,592 / 1,528K | 7.645 / 7.078 | 0 / 1,212K | 181,248 B | 1.256 / 0.637 | 0 / 1,208K | 11.11x / 6.09x | 4.793 / 8,008 / 7,964K | `VERIFIED` / `VERIFIED` / `s VERIFIED UNSAT` |
| 12 | 10,501 | 11.686 / 1,592 / 1,532K | 19.979 / 19.075 | 0 / 1,204K | 264,192 B | 2.252 / 1.574 | 0 / 1,216K | 12.12x / 8.87x | 9.149 / 13,124 / 12,828K | `VERIFIED` / `VERIFIED` / `s VERIFIED UNSAT` |
| 16 | 33,933 | 31.119 / 2,360 / 2,292K | 50.764 / 49.980 | 0 / 1,428K | 501,760 B | 4.723 / 3.971 | 0 / 1,552K | 12.59x / 10.75x | 20.885 / 18,272 / 17,928K | `VERIFIED` / `VERIFIED` / `s VERIFIED UNSAT` |
| 24 | 173,197 | 115.232 / 5,432 / 7,408K | 337.839 / 336.061 | 3,072 / 4,128K | 3,525,632 B | 27.637 / 26.689 | 3,072 / 4,216K | 12.59x / 12.22x | 140.961 / 97,096 / 97,016K | `VERIFIED` / `VERIFIED` / `s VERIFIED UNSAT` |
| 32 | 421,220 | 220.153 / 13,112 / 15,988K | 906.367 / 903.216 | 6,912 / 7,608K | 6,999,040 B | 65.635 / 64.189 | 7,680 / 8,984K | 14.07x / 13.81x | 327.236 / 215,880 / 216,076K | `VERIFIED` / `VERIFIED` / `s VERIFIED UNSAT` |

---

## 6. Prediction Evaluation (L1–L6)

| ID | Prediction | Observed Outcome | Verdict |
|---|---|---|---|
| **L1** | Unmodified `stdlib/theorem/lrat.sio` fails by capacity on `w=4` (`lrat_add_clause4` returns `0` at clause #129 when `LRAT_COUNT == 128`) | `l1_baseline_probe miter_w4.cnf` exited `1` with `L1_CAPACITY_FAILURE`, `reason_code=2`, `failed_at_clause_id=129`, `failed_clause_len=3`, `stored_clauses_before_fail=128`, `total_lits_before_fail=323`, `max_var_seen=50` (out of `cnf_total_clauses=251`, `cnf_total_lits=623`) | **HELD** |
| **L2** | Sounio & C++23 twin return identical verdicts on all valid proofs (all `VERIFIED`) and on `>= 1000` seeded mutations; any disagreement is an ANOMALY | 6/6 valid widths `VERIFIED` across Sounio, C++23 twin, and `cake_lpr`; `1200/1200` seeded mutations agreed (`L2_ANOMALIES=0`): `hint_dropped` 200/200 (200 refuted), `hint_reordered` 200/200 (84 verified, 116 refuted), `literal_flipped` 200/200 (200 refuted), `clause_id_perturbed` 200/200 (14 verified, 186 refuted), `truncated` 200/200 (8 refuted, 192 malformed), `trailing_junk` 200/200 (41 refuted, 159 malformed) | **HELD** |
| **L3** | OLS log-log slope of check time vs $H$ is $1.0 \pm 0.2$ ($[0.8, 1.2]$) for both checkers | Internal `check_ns` vs $H$: Sounio slope = `1.0213` (SE `0.0263`, $R^2=0.99735$); Twin slope = `0.9588` (SE `0.0346`, $R^2=0.99482$). External `wall_us` vs $H$: Sounio slope = `0.9968` (SE `0.0304`, $R^2=0.99629$); Twin external slope = `0.7852` (SE `0.0654`, $R^2=0.97303$, flattened below 0.80 by ~0.6 ms `fork+exec` floor at $w=4,8$) | **HELD** (internal timers for both + external Sounio; twin external floor noted) |
| **L4** | Sounio checker time within `30x` of C++23 twin at every solved width | Max internal ratio = `14.071x` (at $w=32$: `903.216 ms` vs `64.189 ms`); max external ratio = `13.809x` (at $w=32$: `906.367 ms` vs `65.635 ms`). Every width `w=4..32` is `< 14.1x <= 30.0x` | **HELD** |
| **L5** | Sounio peak RSS scales linearly with peak live clauses and stays `<= 8 GiB` at largest solved width | Sounio tracked `peak_heap_bytes` vs `peak_live_clauses`: OLS slope = `101.03 B/clause`, intercept = `131,187.58 B`, $R^2=0.99259$. Kernel `MaxRSS` at $w=32$ (`69,815` peak live clauses): `6,912 KiB` (`wait4`) / `7,608 KiB` (`sacct`) = `0.0066–0.0073 GiB <= 8.0 GiB` (note: `wait4` reported `0` KiB on sub-50 ms `w=4..16` runs) | **HELD** |
| **L6** | Report first width where solver time dominates Sounio check time and proof size | Within $w \in \{4,8,12,16,24,32\}$, CaDiCaL 3.1.0 solved even $w=32$ in `220.153 ms` (vs Sounio `906.367 ms`), so solver time **never exceeded Sounio checking time** (`first_solver_dom_w = none in {4..32}`; note solver already exceeded C++23 twin `65.635 ms` at all $w \ge 4$ and `cake_lpr` `20.885 ms` at $w=16$, `140.961 ms` at $w=24$, while `cake_lpr` took `327.236 ms > 220.153 ms` at $w=32$). At largest measured width $w=32$: CNF = `292,869 B`, LRAT = `4,825,690 B` (`74,985` added, `89,911` deleted, `421,220` hints, `69,815` peak live clauses) | **REPORTED** |

---

## 7. Anomalies

- **Disagreements**: **0 anomalies** across all 6 valid miter proofs (`w=4..32`, 3-way agreement across Sounio, C++23 twin, and `cake_lpr`) and across all `1,200` seeded differential mutations (`L2_ANOMALIES=0`).
- **Measurement observations (non-disagreement)**:
  1. `wait4` `ru_maxrss` returned `0` KiB on fast sub-50 ms child processes (`sounio_w4..w16`, `twin_w4..w16`), whereas Slurm `sacct` reported `1200K–1428K` (`Sounio`) / `1208K–1552K` (`Twin`) and Sounio's internal `mmap`/`mremap` tracker reported `148,480 B` to `501,760 B`. At `w=24` and `w=32`, both `wait4` (`3072K`, `6912K`) and `sacct` (`4128K`, `7608K`) tracked linearly.
  2. External `wall_us` log-log slope for the C++23 twin was `0.7852` (vs internal `check_ns` slope `0.9588`) because `fork+execve` overhead (~`0.6 ms`) is comparable to total check time at `w=4` (`0.322 ms` internal) and `w=8` (`0.637 ms` internal).
  3. On `dl380-dl380-proxmox`, `r-l1-w4-baseline` (`ExitCode 1:0`) and `r-solve-w*` (`ExitCode 20:0`) show `FAILED` in Slurm `sacct` purely because Slurm marks non-zero step exit codes as `FAILED`, even though exit `1` is the expected L1 capacity refusal and exit `20` is the standard DIMACS/SAT Competition `UNSAT` exit code (`job 36059` itself exited `0:0`, `COMPLETED`).

---

## 8. NOT ESTABLISHED

- **Binary LRAT format**: Only ASCII LRAT (`--binary=false`) was implemented and measured; CaDiCaL binary LRAT is not implemented or tested.
- **Formal machine-checked soundness**: `stdlib/theorem/lrat_streaming.sio` is verified empirically by unit tests, 3-way agreement against `lrat_twin` and HOL4/CakeML-verified `cake_lpr`, and `1,200` differential mutations; a Lean 4 formal proof of `lrat_streaming.sio` itself is not established.
- **Source-rebuilt Madaros**: `lrat_stream_check` was compiled on `dl380-dl380-proxmox` using the repository's committed Linux x86-64 Madaros prebuilt (`bin/madaros-linux-x86_64`, sha256 `b1f4d8f03862...`), not a fresh Gen2 source bootstrap rebuild.
- **Widths $w > 32$ and harder SAT families**: On the `RCA` vs unrolled `CLA` miter up to `w=32`, CaDiCaL solved `w=32` in `220 ms` (`4.83 MB` proof); crossover to `T_solver > T_sounio_check` and memory scaling beyond `69,815` peak live clauses (e.g., $w \ge 48$ or multiplier miters) were not run in this sweep.
