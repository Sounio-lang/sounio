# Native GP2 + Warp on NVIDIA L4

Native replay reached publication 0.538 µs earlier than the frozen
Warp arm in this run. The paired throughput interval includes zero.
Identical cubins rule out a change in GPU instructions as the explanation
for the observed timing gap. The experiment does not isolate its cause.

![GP2 and Warp measurements](native.png)

| Arm | B → D release µs | Probe duration µs | M decisions/s | B → B vs D0 µs |
|---|---:|---:|---:|---:|
| Frozen Warp | 39.56 | 45.44 | 72.378 | −0.66 |
| Native | 39.02 | 45.04 | 72.427 | −1.56 |
| Direct fallback | 41.71 | 45.97 | 72.304 | +0.92 |

Native minus frozen Warp, paired 95% intervals

- Release −0.538 µs [−0.781, −0.315]. Native release was 39.017 µs
  [38.642, 39.354]. The direct fallback missed 41 µs at 41.713
  [41.379, 41.983].
- Probe duration −0.397 µs [−0.645, −0.170]. The native probe started
  6.034 µs before the first worker on average.
- Throughput +0.049 M decisions/s [−0.013, +0.116].
- B → B latency −0.898 µs [−1.875, +0.064]. The native cost relative
  to D0 was −1.561 µs [−2.594, −0.580], below the 5 µs upper bound.

Every arm in the table cancelled all 464 CTAs on each of 1521 B → D
diagnostic launches. All six arms passed 11610 separate CPU/device
prefix audits in total. The full 250-step controls reproduced the
357 original and 221 panel rollback cases bit for bit on natural,
forced B and forced D routes in all four blocks. These counts describe
the same controls reused across arms and blocks. The diagnostic launches
do not themselves perform the state audit.

## Scope

Job 49331 compares the original Warp graph branch with Madaros native
graph replay and direct fallback in the same process. The frozen inputs,
six-slot rotations, controls, worker binaries and Warp branch come from
[job 49138](../README.md). This is a paired rerun on the same data.
The executable is a native Sounio ELF. A C++ fixture owns the oracle,
streams, memory, timing and reference arms. No separate historical timing
enters the contrasts. The old executable was hashed, not timed separately.

Job 49327 stopped in the first control on return to C++. It contributed
no measurements. A CPU callback test exposed nonvolatile register
clobbering. The successful run used an explicit ABI bridge and passed
the controls again from the start. A separate CPU test checks five
direct launches and verifies that a failed graph launch is never retried.

The benchmark used the pinned native-v2 compiler and a narrow entry to
the new emitter. A clean rebuild reproduced the executable, shared
fixture and cubins. Job 49340 built Madaros from the seed and verified
both CLI outputs against the frozen PTX. The primary kernel used 168
registers with zero spills. The instrumented kernel used 128 registers
with 132 bytes each of spill loads and stores. Both used 16 shared bytes.
The graph path checks five kernel nodes, with priority −2 on the probe
and zero on the others. The fallback masks the capture symbol before
preparation. It exercises direct issue on the same driver.

## Measurement

The 192 sequences contain 22016 batches. The previous-B, Value-W232,
Distance-W0 filter retained 1935 batches, 1428 B → B and 507 B → D.
Throughput counts 65536 decisions per selected batch using the mean of
within-batch median CUDA event times over twelve rotations after two
warmups. It excludes graph setup, state restoration, CPU preparation
and transfers. It does not estimate whole-policy throughput.

Release runs from the earliest worker entry to immediately before
the publication store. Probe duration starts inside the probe itself.
These are separately aggregated medians of three timestamped replays
per B → D case. Intervals use 20000 paired whole-sequence bootstrap
draws stratified by six families. Comparisons are marginal.

[Paired contrasts](paired.csv) · [Timing](effects.csv) ·
[Stage timestamps](stages.csv) · [Cancellations](cancellations.csv) ·
[Graph setup](setup.csv) · [CLI validation](cli.log) ·
[Job](job.log) · [Raw log hashes](logs.sha)
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/README.md)
