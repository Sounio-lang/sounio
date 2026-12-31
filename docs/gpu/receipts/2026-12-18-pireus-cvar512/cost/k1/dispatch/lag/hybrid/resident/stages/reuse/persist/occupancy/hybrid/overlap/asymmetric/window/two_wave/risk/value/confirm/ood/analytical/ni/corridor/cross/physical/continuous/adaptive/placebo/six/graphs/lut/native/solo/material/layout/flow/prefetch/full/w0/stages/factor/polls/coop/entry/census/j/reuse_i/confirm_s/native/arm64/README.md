# GP2 W0 on Linux AArch64 · Spark 3c59 · 2026-12-31 UTC

Slurm job 63529 ran the Sounio ARM64 host. Job 63535 ran the C++ control
on the same Grace Blackwell GB10, driver 580.178.04. Both completed.
Keep I on this GPU. S passed the D → B cost gate alone with either host.

|Host|Arm|Wall M decisions/s|D → D µs|D → B µs|
|---|---|---:|---:|---:|
|[Sounio](sounio/results.csv)|I|99.396|606.139|718.689|
|Sounio|S|99.373|606.364|718.645|
|[C++](cpp/results.csv)|I|99.388|605.562|717.900|
|C++|S|99.368|605.975|718.148|

|S versus I|Sounio estimate [paired 95% CI]|C++ estimate [paired 95% CI]|
|---|---:|---:|
|Throughput gain %, lower > 0|−0.0226 [−0.0633, +0.0234]|−0.0205 [−0.0549, +0.0151]|
|D → D saved µs, lower > 0.5|−0.225 [−0.558, +0.105]|−0.413 [−0.677, −0.143]|
|D → B added µs, upper < 2|−0.044 [−0.567, +0.469]|+0.249 [−0.381, +0.878]|

[Sounio relative to C++](hosts.csv) gained 0.0078% [−0.0876, +0.1120]
with I and 0.0057% [−0.1069, +0.1165] with S. Changing hosts shifted the
S versus I throughput estimate by −0.0021 percentage points [−0.0576,
+0.0587]. These results do not establish equivalence. The jobs ran in
fixed order, one per host. Host and period effects remain confounded.
Within each job the ISSI and SIIS layouts balanced slots, with IIII
and SSSS controls. Both same-worker slot contrast intervals include
zero on both hosts. The earlier job 63297 ran on a different Spark.

## Execution and checks

The historical bootstrap binary could not compile this host. Madaros
was rebuilt on x86-64 from 14c61f4ab3651559b43e8b1a114df5365e9527c0
using bin/souc-lean-single-x86_64. That revision already contains the
indirect stack argument support from 0f9e491320. The GP2 stdlib modules
come from the benchmark branch at 7843a9d1b7. See [build hashes](build.sha).
The source changes between x86-64 and ARM64 mirror hosts are the syscall
numbers for clock_gettime, read and mmap. Build paths appear in compiler
diagnostics embedded in the ELF and can affect binary hashes.

An independent C callee on ARM64 verified the eleven integer and pointer
arguments of the indirect launch signature on 257 consecutive calls.
The 132,240-byte Sounio mirror drives CUDA directly. The C callee is
used only in the separate ABI test. A separate C++ oracle generated
fixtures before each run. The ARM64 loader checks printed SS, IS, II,
XX before the control run. The deployment ELF was cross-compiled.
Measurements use the strict mirror with both arms.

Both jobs used the same 12 cubins and all five original panels. The
control host and oracle hashes match job 63297. Per host, 67,977 seeds,
960 sequences, 110,080 batches, 42,505 D → D and 11,144 D → B transitions
passed the original log and layout checks. All five modes passed, with
zero CPU/PTX differences on defined fields. Five undefined prefix fields
remain excluded. Natural and forced B/D routes passed 250-step bitwise
rollback on 1,151 fresh cases and 357 shared controls repeated per panel.
Both hosts used the same cases.

## Replay

In each of sounio and cpp run native/analyze.py without arguments and
verify replay.sha with sha256sum -c. In this directory run
native/compare_hosts.py. The shared 50,000 paired bootstrap draws use
seed 59273, resampling panels and sequences within the six families.
Intervals reflect workload sampling. No host equivalence margin was set.
