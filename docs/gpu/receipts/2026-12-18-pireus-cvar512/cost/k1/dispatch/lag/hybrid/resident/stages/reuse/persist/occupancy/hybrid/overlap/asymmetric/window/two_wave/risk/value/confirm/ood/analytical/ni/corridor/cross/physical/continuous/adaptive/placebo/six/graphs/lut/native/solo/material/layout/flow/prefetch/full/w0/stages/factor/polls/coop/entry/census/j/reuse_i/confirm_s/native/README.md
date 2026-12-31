# Native GP2 StartD mirrored crossover · 2026-12-30 UTC

See the [native E2E measurements](e2e/README.md) for the follow-up without the C++ oracle.

See the [Sounio seed replay and CPU oracle](oracle/README.md) for the fixture and lane comparisons.

See the [native ARM64 follow-up](arm64/README.md) for the matched Sounio and C++ runs on Spark 3c59.

The L4 cleared all three prespecified margins. The RTX A5000 cleared
none. The GB10 cleared only the D → B cost margin. Prefer S with I
fallback on the tested L4 and retain I on A5000 and GB10. The A5000 wall interval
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

## Blackwell follow-up

Slurm job 63297 on spark-8e54 completed all five panels in 01:13:07,
exit 0. The [GB10 results](121/results.csv) use the original gates.

|Metric|I|S|Paired contrast [95% CI]|Gate|
|---|---:|---:|---:|---|
|Wall M decisions/s|99.524131|99.524859|+0.000731% [−0.029497, 0.031148]|FAIL|
|D → D µs|605.082|605.264|−0.182 saved [−0.450, 0.084]|FAIL|
|D → B µs|715.629|716.151|+0.522 added [−0.029, 1.059]|PASS|

GB10 ISSI and SIIS gains were +0.0051% and −0.0036%. IIII and SSSS
inner slot effects were −0.0015% and −0.0013%. All four intervals
include zero. The GB10 wall difference is unresolved at this precision.

## Common analysis

We reused the [five frozen panels](../protocol.md) on all three devices.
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

The GPU logs passed every mode for both arms on each GPU, including exact CPU/PTX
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
* GB10 sm_121 used the [assembled workers](121/assembly.txt) and the
  ARM64 C++ Driver API adapter. The first request 62406 was blocked by
  GPU-GUARD. After an authorized temporary pause of idle host inference,
  job 63297 passed all five modes on every panel. The ARM oracle matched
  the frozen input and output hashes. The service restarted after the job.
  Compare S and I within each board. Cross-board wall rates include host
  implementation differences. GB10 does not validate native ARM64 codegen.

The pinned Madaros compiled the Sounio emitter and x86-64 hosts directly.
The full compiler with the new CLI was not bootstrapped. The four StartD
PTX outputs matched the frozen PTX byte for byte before retargeting.
ptxas 12.9 assembled both arms for all targets. The two L4 S cubins
differed from the historical binaries. Every other L4 cubin matched.
Use this run for within-device comparisons. The letters identify the entry algorithms.

The per-device directories contain input and kernel hashes, assembly
logs, panel validation manifests, slot estimates and paired nanosecond
totals. Run native/analyze.py from each result directory and check
replay.sha. Raw compressed logs are retained in the local experiment
scratch area with SHA-256 digests in validation.csv.
