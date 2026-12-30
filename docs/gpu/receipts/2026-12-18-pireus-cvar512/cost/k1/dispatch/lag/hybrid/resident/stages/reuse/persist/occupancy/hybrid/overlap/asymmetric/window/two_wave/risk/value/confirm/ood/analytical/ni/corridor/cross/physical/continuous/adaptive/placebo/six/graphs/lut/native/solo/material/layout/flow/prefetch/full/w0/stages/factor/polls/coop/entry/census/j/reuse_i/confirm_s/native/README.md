# Native GP2 StartD mirrored crossover · 2026-12-30 UTC

The L4 cleared all three prespecified margins. The RTX A5000 cleared
none. Keep I available on both, prefer S on the tested L4, and retain I
as the conservative choice for the A5000. The A5000 wall interval
supports neither a clear win nor a clear loss for S.

|Device|I → S M decisions/s|I → S D → D µs|I → S D → B µs|
|---|---:|---:|---:|
|L4 sm_89|87.707 → 87.769|682.001 → 680.501|799.082 → 799.797|
|RTX A5000 sm_86|100.316 → 100.258|593.093 → 592.480|696.216 → 696.728|

|Paired contrast and strict gate|[L4](89/results.csv) estimate [95% CI]|[RTX A5000](86/results.csv) estimate [95% CI]|
|---|---:|---:|
|Wall gain %, lower > 0|+0.071 [0.012, 0.135]|−0.058 [−0.481, 0.194]|
|D → D saved µs, lower > 0.5|1.499 [0.994, 2.049]|0.613 [0.192, 1.101]|
|D → B added µs, upper < 2|0.715 [0.143, 1.338]|0.512 [−1.167, 2.803]|

We reused the [five frozen panels](../protocol.md) on both devices.
Each device ran one allocation with five sequential panels, 67,977 seeds,
960 sequences, 110,080 batches, 42,505 D → D and 11,144 D → B.
The 50,000 paired bootstrap draws with seed 59273 resample panels and
sequences within six families. These pointwise intervals describe the
workload variation within one run per device. They cannot quantify
between-allocation or between-board variance. Wall time includes map,
reset, dispatch and fence. Graph events exclude the map.

The physical slots matter. With ISSI alone the S wall gains were
−0.293% on L4 and −0.253% on A5000. SIIS gave +0.437% and +0.138%.
Inner versus outer controls IIII and SSSS gave −0.353% and −0.403% on
L4 and −0.339% and −0.219% on A5000. The primary contrast weights the
two mirror orientations equally. The controls do not adjust the estimate.

## Validation and provenance

The GPU logs passed every mode for both arms, including exact CPU/PTX
comparisons on defined state, output, trace and routing fields. As in the
parent protocol five undefined prefix diagnostics are excluded. The
250-step rollback checks covered 1,151 fresh cases per device plus
357 shared controls repeated on each panel under natural and forced B/D.
The audit used ISSI. All timed layouts checked endpoints outside timing.
The same cases were reused across devices.

* L4 ran in Kubernetes pod gp2-native-1230 on r770-proxmox with the
  existing inference service left running. The [loader](89/loader.txt)
  returned SS with both workers, IS without S16, II with S250 also invalid
  and XX without either usable worker. A separate [deployment pass](89/fallback.txt)
  on panel zero completed all modes with both S modules absent.
* RTX A5000 ran in Slurm step 62391.0 (COMPLETED, exit 0, 01:18:25).
  Its scratch directory was job-private. The returned archive included
  logs, group data, oracle and sensor outputs. Per-panel stderr was
  retained only for L4. The earlier staging attempt 62383 failed before
  measurement because the temporary directory did not persist.
* GB10 sm_121 has [assembly records](121/assembly.txt) only. The ARM64
  oracle reproduced groups, bank, ids and oracle.log for panel zero.
  Slurm GPU-GUARD rejected 62406 before execution due to about 105,629 MiB
  of external unified memory usage. The held request was cancelled. The
  other GB10 was allocated. No Blackwell GPU result or parity claim.
  The ARM64 C++ host adapter compiled but has no GPU validation.

The pinned Madaros compiled the Sounio emitter and x86-64 hosts directly.
The full compiler with the new CLI was not bootstrapped. The four StartD
PTX outputs matched the frozen PTX byte for byte before retargeting.
ptxas 12.9 assembled both arms for all targets. The two L4 S cubins
differed from the historical binaries. Every other L4 cubin matched.
Use this run for within-device comparisons. The letters refer to the
entry algorithm, not identity across assembler builds.

The per-device directories contain input and kernel hashes, assembly
logs, panel validation manifests, slot estimates and paired nanosecond
totals. Run native/analyze.py from each result directory and check
replay.sha. Raw compressed logs are retained in the local experiment
scratch area with SHA-256 digests in validation.csv.
