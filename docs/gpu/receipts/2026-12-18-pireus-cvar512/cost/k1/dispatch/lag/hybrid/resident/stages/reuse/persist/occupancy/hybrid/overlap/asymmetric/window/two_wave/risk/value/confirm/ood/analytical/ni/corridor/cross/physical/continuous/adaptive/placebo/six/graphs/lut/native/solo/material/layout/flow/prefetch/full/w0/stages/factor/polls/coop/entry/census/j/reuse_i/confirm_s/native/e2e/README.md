# GP2 from frozen seeds to CUDA Graphs · 2026-12-31 UTC

Both architectures independently regenerated the 21,835 controls and
67,977 panel records in Sounio. The [x86-64](x86_64.txt) and
[AArch64](aarch64.txt) preparation jobs used the original policy,
schedule, score rows and accepted seed manifests. Every one of the
[58,023,496 fixture bytes](generated.sha) matched across architectures
by cmp. See [CPU accounting](prepare.psv). This replays the same five
panels and does not expand the independent sample.

The GPU packages contain the Sounio bank and map programs, the Sounio
mirror host and 12 frozen cubins. Neither package includes the C++
oracle. The launcher rejects its presence, checks hashes and sets
GP2_ORACLE_DIR before entering the mirror job. Shell scripts handle
staging and execution. Python analyzes the logs after execution.
No change to the existing offline PTX/cubin build or deployment defaults.

## NVIDIA L4

The x86-64 path ran on r770-proxmox in Kubernetes pod gp2-e2e-1231b
with the existing inference service active. A request for 10 GiB was
unschedulable. The run reserved 6 GiB with the same 14 GiB limit.
All [five panels](89/validation.csv) passed the host verification
including the final audit. H16K1 checked 1,151 panel rollbacks plus
357 shared control rollbacks repeated on each panel. CPU generation
took 1,074.876 s with 32 cores. During replay the Sounio bank, maps
and hash checks took 535.98 s, and the complete host pipelines took
4,481.52 s summed across panels. See [stage times](89/durations.csv).

|[Paired comparison](89/results.csv)|I|S|S relative to I [95% CI]|Gate|
|---|---:|---:|---:|---|
|Wall M decisions/s|87.749|87.782|+0.037% [−0.032, +0.105]|Fail|
|D → D µs|681.368|679.979|1.389 saved [0.986, 1.778]|Pass|
|D → B µs|798.746|799.200|0.454 added [−0.190, 1.072]|Pass|

The [earlier L4 measurement](../89/results.csv) cleared all three gates.
This replay supports the D → D improvement and limits the D → B penalty,
but the wall interval includes zero. The two measurements do not isolate
the effect of the oracle language on throughput.

## NVIDIA GB10

Spark 8e54 ran the AArch64 Sounio mirror in [Slurm job 64342](gpu.psv)
for 01:28:36, exit 0. All [five panels](121/validation.csv) passed
including the final check on each panel. Rollback counts matched the L4.
The two devices used identical regenerated inputs and schedules. The
[ARM preparation](aarch64.txt) ran on Spark 3c59 with eight CPU cores
in 2,944.024 s. Bank, maps and hash checks took 1,075.51 s and the
complete host pipelines took 4,235.04 s on 8e54. See [stage times](121/durations.csv).

|[Paired comparison](121/results.csv)|I|S|S relative to I [95% CI]|Gate|
|---|---:|---:|---:|---|
|Wall M decisions/s|99.137|99.118|−0.018% [−0.072, 0.045]|Fail|
|D → D µs|606.551|606.669|−0.118 saved [−0.412, 0.194]|Fail|
|D → B µs|720.838|720.370|−0.468 added [−1.319, 0.531]|Pass|

Retain I on GB10. S meets the D → B cost limit, with no demonstrated
throughput or D → D advantage on this board. GPU job 64306 on 3c59
was cancelled while pending. The first 8e54 submission, 64340, failed
before launch due to scratch directory ownership. Correcting the owner
allowed the same package to run. The idle inference service was paused
on 8e54 and returned HTTP 200 after restoration.

## Interpretation and replay

The original paired bootstrap resamples five whole panels 50,000 times.
The analysis checks 110,080 scheduled batches including 42,505 D → D
and 11,144 D → B. The 10 control batches are excluded from timing.
The strict gates require the lower wall gain bound above zero, lower
D → D saving above 0.5 µs and upper D → B cost below 2 µs. Throughput
uses the mirrored wall intervals and excludes preparation. Host pipeline
times include transfer, startup, controls and verification.

From the device directory run the native benchmark's analyze.py without
arguments and then run `sha256sum -c replay.sha`. The paired.npy files
retain the sufficient statistics. Raw log digests are in validation.csv.
