# Symmetric integer lifting on NVIDIA L4

[GP2 performance reference on L4](../../../benchmarks/gpu/GP2.md) · native W0 without Value prediction.

The fixed Round-2 schedule compiles as two direct literal calls to the Madaros
CPU primitive and as two sm_89 PTX kernels. The PTX emitter specializes those
plans and keeps the doubled A coordinates and the changing B coordinate in
registers. Its input is the fixed seed and deterministic schedule in
`cpu_trace.sio`. This is a standalone PTX benchmark.

From the repository root, with a rebuilt `MADAROS_RAW_BIN` and an admitted L4:

```bash
bench_dir=$(mktemp -d)
cp scripts/benchmarks/pireus_lift_l4/{emit_ptx.py,run_l4.py} "$bench_dir/"
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
bin/madaros build scripts/benchmarks/pireus_lift_l4/cpu_trace.sio -o "$bench_dir/cpu_trace.elf"
"$bench_dir/cpu_trace.elf" > "$bench_dir/cpu_trace.bin"
python3 "$bench_dir/emit_ptx.py" "$bench_dir/lift_sm89.ptx"
python3 "$bench_dir/run_l4.py" "$bench_dir"
```

The validation launch materializes all 16 physical words after each forward
step. The inverse checks the changing physical words at every step against
that verified forward trace. The complementary slots are constant, and the
starting state is verified at the end. The frozen base readout is checked
across all 16 coefficients for every forward step.

CUDA-event timings use seven runs with trace disabled, separately for a
million-step chain and an aggregate of 250 independent 4,000-step chains.
The latter repeat the same deterministic input stream. Every timed launch
has an output domain/parity guard and is checked at its endpoint. Timing
excludes JIT, trace transfers, and host verification.

## Cross-shear comparison

The second kernel inserts an even shear after the first plane and before the
second. Its fixed associator is `[e3,e10,e6] = 2e15` with signed source
residues modulo 256, gamma 16, and symmetric rounding. The inverse undoes
the second plane, subtracts the same cross increment, undoes the first
plane and then removes the inputs. The state complement is fixed by both
the two rotations and the cross-shear.

Generate `baseline_sm89.ptx` with the default emitter and
`cross_sm89.ptx` with `emit_ptx.py --cross`. For
`baseline_cpu_trace.bin` build and run `cpu_trace.sio` as above. For
`cross_cpu_trace.bin` use the same source and schedule, replacing
`sedenion_so4_lift_step_i64` with `sedenion_so4_cross_lift_step_i64`
before compiling with Madaros. In the directory containing both kernels
and both traces, use:

```bash
python3 compare_cross_l4.py "$bench_dir"
```

Both variants receive the full trace check first; the timed runs then
alternate the kernel order and keep trace disabled.

## Cross-shear placement comparison

Both variants use the same Q16 coefficients and bounded signed residues.
In the `interleaved` variant the cross-shear reads the output of plane0
and updates the input of plane1. In the `before` variant it reads plane0
before either plane runs. The inverse of the latter first undoes both planes,
then subtracts the same rounded cross increment, then removes the inputs.

Generate `interleaved_sm89.ptx` with `--cross`, and `before_sm89.ptx` with
`--cross-before`. Build the two CPU traces from `cpu_trace.sio` by replacing
`sedenion_so4_lift_step_i64` with `sedenion_so4_cross_lift_step_i64` and
`sedenion_so4_cross_before_step_i64` respectively. Write the traces to
`interleaved_cpu_trace.bin` and `before_cpu_trace.bin`, then run:

```bash
python3 compare_cross_l4.py "$bench_dir" --variants interleaved before
```

## Guarded D recurrence against pure Q20

The separate mixed-precision benchmark uses the Q-sweep SplitMix64 streams
768–1023, live gain 2/32 and symmetric rounding. The fixed D implementation
in `stdlib/algebra/sedenion_adaptation.sio` accepts two cutoffs after the
step and inputs. Use `(262148, 262146)` in both directions. E355 checks the
literal domain for 4/5 and the odd domain for 2/3. The body also narrows the
latter to 262143 on even inputs. Indirect calls reject invalid cutoffs
before committing state. The prior Q16 API and its angle schedule are unchanged.

Each of the three nontrivial decisions reads the source at the instant of
the shear. It selects Q18 inside the certified interval and Q20 otherwise.
The PTX schedule has fixed odd sources for those coefficients, as both
initial states have odd a0 and a3 and every change is even. The two
other coefficients agree globally. Scaling the Q18 magnitude by four
allows both paths to use the same split product with denominator 2^21.
This changes coefficient selection while keeping 64-bit state arithmetic.

Induction starts with equal states. The drive and cross increment therefore
agree. E355 or the Q20 fallback gives equal increments for each successive
shear, preserving state equality even when the next source crosses a cutoff.
Each inverse shear reads an unchanged source after undoing the later shears.
It repeats the same choice without a precision log. The inverse recovers
the cross increment before subtracting the external drive. This argument
assumes the checked state domain and the same inputs in reverse order.

From the repository root, run the reference on a CPU with GCC, OpenMP
and NumPy. The last command runs on the L4 with the CUDA driver. For
separate hosts transfer the Python files and oracle.json to the L4 worker.

```bash
work=$(mktemp -d)
cp scripts/benchmarks/pireus_lift_l4/{emit_ptx.py,run_l4.py,mixed_cpu.py,mixed_oracle.c,mixed_l4.py} "$work/"
cd "$work"
gcc -O3 -fopenmp -shared -fPIC mixed_oracle.c -o mixed.so
python3 mixed_cpu.py
python3 mixed_l4.py
```

The oracle counts fallback candidates and Q18 disagreements at the 4/5
site and both 2/3 sites on the Q20 path. It does not count GPU instructions.
The stress state targets the first odd witnesses at both coefficients on
stream 768. The unguarded Q18 control must diverge on the first stress
step. Both checked kernels must match the Q20 oracle after 1, 250, 4000,
one million and ten million steps, and recover the initial state in reverse.
RATE rows report millions of updates per second forward and reverse.
TIMES contains CUDA event milliseconds for 21 measurements per direction
after two warmups. The two methods alternate order. The 4000-chain batch
cycles through the 256 streams for throughput.

### Native D arithmetic

With a Madaros rebuilt from this tree, run in the same working directory
as above, using the same oracle.json.

```bash
"$MADAROS" --emit-pireus-d-ptx > d.ptx
python3 mixed_l4.py --native d.ptx
```

The flag emits scoped inline PTX blocks for the four symmetric increments.
Each block reads a signed doubled coordinate in `%d_src` and writes
`%delta`. The harness binds the operand register and supplies the loop,
schedule, add/sub direction, physical state checks and CUDA launch. This
is an explicit lowering for D arithmetic. General Sounio calls still use
their existing lowering.

The original split-product Q20 kernel (`q20`) runs alongside guarded Q18
(`native`) and a control using the same new arithmetic with fixed Q20
coefficients (`pure`). Launch order rotates over 21 measured repetitions.
The two new paths use shifts for 1/2. For the other magnitudes write
`abs(x) = hi * 2^32 + lo` and select the aligned factor k per shear.
The rounded quotient is exactly

    ((lo * k + 2^20) >> 21) + ((hi * k20) << 11)

because a nonzero high word always implies Q20 or an exactly rescaled
factor. Both products have 32-bit operands and 64-bit results. The probe
compares 392 mixed increments with arbitrary-precision integer Q20 before
testing trajectories. It includes both parities and both signs near the
cutoffs, the high-word transition and the state bounds.

### Complete native D benchmark on L4

For the fixed D schedule use the following from the repository root.
The build needs a current x86-64 Linux Madaros, GCC and OpenMP. The GPU
run needs the NVIDIA driver. Neither command needs Python.

```bash
bench=scripts/benchmarks/pireus_lift_l4
work=$(mktemp -d)
MADAROS=/absolute/path/to/madaros "$bench/native_d.sh" build "$work"
"$bench/native_d.sh" run "$work"
```

For a separate L4 worker, transfer the working directory and use the
same benchmark scripts there. The independent C oracle runs only at
build time. The ELF compiled from benchmarks/gpu/pireus_d_native_l4.sio
reads its 122880-byte little-endian i64 reference on stdin. All device
launches, copies, checks and timings are performed in Sounio.

Madaros `--emit-pireus-d-kernel` emits a complete sm_89 PTX module with
`lift_fwd` and `lift_rev`. The default is optimized Q20. Add
`--guarded-q18` for the E355-bounded increments and `--stress` for the
threshold-crossing initial state. The emitter owns the centered SplitMix64
drive, chiral schedule, cross-before shear, state checks and reversal.
This is an explicit specialization of D at gain 2/32. The previous
block emitter and Python harness remain available for historical comparisons.
The SHA-256 manifest pins the four PTX files from job 39240 and the packed
oracle. The optional trace pointer in the historical ABI is reserved for
one chain only. This benchmark always passes zero.

Both methods check 256 streams at five horizons per panel and verify the
six-word records again after every timed launch and inverse. Mode 0 is Q20
and mode 1 is guarded Q18. NS rows give chains, mode, forward and reverse
CUDA event nanoseconds, then synchronized host nanoseconds in the same
order. Host intervals include event instrumentation. Both exclude output
download and validation. The summary uses 21 measurements per method
after two warmups, alternating the launch order. Round-trip throughput
uses two million updates divided by the median of paired durations.

The host prepares one `CudaTimedLaunch` after opening the context and
uses it for both panels. It resolves the launch, event record, synchronize,
elapsed-time and download functions once. It reuses two events and a
single elapsed-time buffer, with no Sounio allocations in the prepared
launch or download operations. Argument cells are prepared once per
horizon outside the repetition loop. Keep the context current and use
one timer per submitting thread. The benchmark owns these resources
for its process lifetime.

For an A/B comparison, build the prior host from `307f5d4a2` with its
matching stdlib and the same Madaros. Use the same four PTX files and
oracle for both hosts. Run the two executables in ABBA order under one
GPU allocation. The event interval includes any idle time between the
first event and kernel submission. A change in this interval alone
does not establish a change in kernel execution speed.

### Comparing native launch strategies

After the native build, use `"$bench/native_d.sh" compare "$work"` on
the L4. This runs the same executable with `--compare-launch`. The
original `run` command remains available. The comparison requires CUDA
stream capture, graph instantiation with flags, upload and replay.

Each timed group runs eight independent forward/inverse pairs in order.
Each kernel still processes either 250 × 4000 or 4000 × 250 updates.
Each inverse consumes its own forward result, with distinct output
slices for all 16 launches. Before each group the driver fills the outputs
with 0xa5 and fences the fill. After each group the host compares every
forward result and every inverse, including status. Both operations are
outside the timed interval. The five long-horizon checks use one pair
per method, precision and panel.

The synchronous host waits after each kernel on the default stream.
The asynchronous host enqueues 16 kernels on one nonblocking stream
and waits once. Replay uses the same stream and one preuploaded graph
for those 16 kernels, also with one wait. Order rotates over 21 groups
after two warmups per method. The graph is released after each shape.
The capture API and queue must stay on the same thread and context.
End every successful begin with ce_graph_finish, including failed
submissions. Keep the captured buffers and modules alive through replay.

The comparison writes launch.log and launch.csv. Repetitions 0 and 1
are warmups. Host wall time includes event instrumentation and completion.
Synchronous event time sums individual intervals. Other event times
cover the entire group. The separate submission interval excludes the
event calls and completion wait, and is unavailable for synchronous calls.
Rates use the median host interval over 16 million updates. Per-kernel
times divide the median group interval by 16. Setup lines measure one
context and device allocation, shared timer, stream, graph symbols, both
modules per panel, argument storage per shape, then capture through
synchronized upload per graph. The first graph is a two-node validation
graph and may incur one-time initialization. Setup is outside the medians.

### Persistent D with conditional rollback

From the repository root, with an x86-64 Linux Madaros rebuilt from this
tree, use a separate directory for the persistent modules.

```bash
bench=scripts/benchmarks/pireus_lift_l4
live=$(mktemp -d)
MADAROS=/absolute/path/to/madaros "$bench/persistent.sh" build "$live"
"$bench/persistent.sh" run "$live"
```

The build generates a Sounio host ELF, four sm_89 modules and an independent
Q20 oracle with GCC/OpenMP. Transfer the directory to an L4 worker for
the second command if needed. The run checks the manifest, then writes
run.log and timings.csv. The compiler flag is `--emit-pireus-d-persistent`,
optionally with `--guarded-q18` and/or `--stress`. Keep the separate
directory because the earlier kernels use the same filenames.

Each lane owns a 56-byte VRAM record. Six signed words hold the four
doubled dark coordinates, b0 and a learned scalar. A seventh word counts
consumed windows. The fixed initial coordinates and remaining b values
match the earlier D schedule. Each invocation of d_window runs one
consecutive window. The two methods use disjoint buffers initialized
once per configuration. The host alternates submission order, waits once
per group of 16 windows and never restores or reads the model between
groups. Two warmups and 21 measured groups advance the same trajectory.

The synthetic signal is the previous centered eta divided by two, plus
a level alternating between +64 and -64 every eight windows. The final
sample gets +4096 when (lane + window) mod 8 is zero. The prediction is
the current scalar, initially zero. For residual e, update the scalar by
floor((e + 4)/8) and inject 2e into a0 before D's cross shear. Any
abs(e) > 1024 rejects the entire window after computing the candidate.
The gate sees the residual only. Restore the six starting words from
registers and advance the cursor even on rejection. A physical guard
failure produces status 2 and fails validation. The oracle reports
pre-update prediction RMSE on clean windows versus a frozen zero
predictor, counting each distinct input stream once.

The benchmark keeps all 368 candidate and committed records per lane
for validation. This audit buffer costs 112 bytes per lane per window.
It is separate from the fixed-size model and is never read by a kernel.
After both trajectories complete, the host checks every audit word and
the final live buffers. Throughput counts attempted steps, including
rejections and audit writes. It excludes preparation and final readback.
The 4000-chain shape repeats 256 streams. The 250-chain shape uses 250.
Timing rows 0 and 1 are warmups. Group time includes CUDA events and
completion. Submission time measures 16 enqueue calls or one graph launch.

### Three-tier persistent D

Run from the repository root with a rebuilt Madaros and an allocated CUDA GPU.

```sh
bench=scripts/benchmarks/pireus_lift_l4
live=$(mktemp -d)
MADAROS=/absolute/path/to/rebuilt/madaros "$bench/persistent.sh" build "$live" --three-tier
"$bench/persistent.sh" run "$live" --three-tier
"$bench/three_tier_controls.sh" "$live"
```

The optional mode keeps 80 bytes per lane resident across 368 windows.
It predicts a synthetic scalar with frozen core 5 plus session plus fast
correction. Each pre-update residual drives D and updates the fast correction
by floor((error + 4)/8). The four D coordinates evolve alongside the scalar.
The readout does not use them. This tests state isolation and adaptation,
without attributing predictive gains to D.

At each accepted window, a mean offset from core plus session of at least
32 in magnitude contributes to a same-sign streak. Four such windows
replace the session with their rounded mean target minus core, reset the
fast scalar and clear pending evidence. Smaller offsets clear the streak.
An absolute error above 1024 rejects the entire window. The kernel restores
the four D coordinates and scalar from registers, leaves core, session and
pending evidence intact, and advances the input cursor. A spike at the
last sample of window 147 tests rejection just before consolidation.

The C oracle produces reference.bin and adaptation.csv. The native host
checks 18 audit words per lane per window after the run, including candidate,
committed state and squared prediction error. Audit storage is separate
from persistent state. The controls inject faults in scratch PTX copies.
Omit --three-tier from both build and run for the original benchmark.

### Predictive Box-Kite planes versus scalar only

```sh
bench=scripts/benchmarks/pireus_lift_l4
live=$(mktemp -d)
MADAROS=/absolute/path/to/rebuilt/madaros "$bench/boxkite.sh" build "$live"
"$bench/boxkite.sh" run "$live"
"$bench/boxkite.sh" controls "$live"
```

Both modes use the same inputs, gating, consolidation schedule and audit ABI.
The scalar-only control skips D. The Box-Kite mode stores integer dark
coordinates directly. E354 checks disjointness and ellipticity of the literal
schedule in the companion Sounio test. The emitter checks the same schedule
with sedenion_boxkite_cms_status. The specialized PTX uses independent clocks
and no associator coupling. This is a predictive use of the partition, not
the library's simultaneous two-plane update.

For each active plane apply u' = u + eta + k v, v' = v - u'.
Read each plane as r = -u - 2v. Predict 5 + r_session + r_fast before
learning. The two scalar audit slots are recomputed from the planes on entry.
For the fast plane (2,3), k=1 and eta=floor((error - 4u + 4)/8) - v.
For the session plane (0,1), k=2 and eta=target - u at consolidation only.
Then r' = u' - 2v = target exactly. Clear both fast coordinates on transfer.
A rejected window restores both fast coordinates and leaves session untouched.
The stress case starts session at (262144,-131072), also reading zero.

The CSV columns are steps, window, level, rejection, session and fast readouts
after the window, then core, session and online RMSE over unique streams.
Use persistent.sh with --three-tier to run the historical scalar plus D panel.

### Four-way damping comparison

The Box-Kite build above now emits four modes. Run `boxkite.sh reverse DIR`
for the opposite launch order and `boxkite.sh scores DIR` to check mapped
states and pool the reference SSE over physical lanes. Keep the stdout of
each GPU run separately, as the per-mode scratch logs are overwritten.

A is scalar only. B is the fixed pair above. C uses the same session and
fast pair as B but, for |error| <= 12, chooses the innovation so that the
new fast velocity is floor((error + 8)/16), independent of old velocity.
Above 12 it uses B. The decision uses the current residual after prediction.
D is the quantized direct form of B with scalar session and fast state (u,r).
Set u' = floor((4u + error + 4)/8) and r' = r + u + u'. This follows by
substituting r = -u - 2v and v' = v - u' into B. The direct control starts
at zero even on stress, where the large initial session pair reads zero.
Its stress run tests readout equivalence, not a second large-coordinate lift.

The scores command checks B against D after mapping the candidate and
committed states, including all session and audit fields. It uses the same
binary records that the native GPU host checks on every run. For each lot
the categories partition the 368 windows into 6 level changes, 329 other
clean windows and 33 rejections. Each row covers one million samples.
For a category take sqrt(sum(sse)/(1000000 * count)), including repeated lanes.

### Six-model generalization grid

From the repository root with a rebuilt Madaros and an L4 allocation for
the GPU phases, use a fresh directory and preserve both run orders.

```sh
b=scripts/benchmarks/pireus_lift_l4
d=$(mktemp -d)
MADAROS=/absolute/path/to/rebuilt/madaros "$b/generalize.sh" build "$d"
"$b/generalize.sh" oracle "$d"
"$b/generalize.sh" scores "$d"
"$b/generalize.sh" run "$d" >"$d/forward.txt"
"$b/generalize.sh" reverse "$d" >"$d/reverse.txt"
"$b/generalize.sh" controls "$d"
awk -f "$b/generalize_timing.awk" "$d/forward.txt" "$d/reverse.txt"
```

A through D retain the previous update rules. E applies C's threshold of
12 in D's direct coordinates. F replaces C's threshold with the floor of
three times the previous mean absolute prediction error, clamped to [4,128].
Initialize the Q8 mean at 4. Update it after prediction with weight 1/64
and nearest rounding (ties up). Keep it across consolidation and restore its
window-start value on rejection. All modes reserve the same extra i64 in
the live state and audit row. The controls corrupt F's session, fast pair,
core and mean separately on scratch copies.

The four low lane bits select noise multiplier 1 or 4, alternating level
magnitude 48 or 128, dwell 8 or 32 windows, and shock period 8 or 32 windows.
The level starts positive at window zero and alternates sign thereafter.
A +4096 shock hits the last sample when window modulo period equals 3.
The gate still uses absolute residual above 1024. Each batch contains the
whole grid, so rates measure mixed workloads. Group scores by summing SSE
and dividing by summed samples before taking the square root. Jump includes
window zero. Steady includes all accepted non-jump windows.

SplitMix64 stream ID is 7340032 + 512*panel + 256*(steps==250) + lane%256.
Each panel uses 250 unique streams at 4000 steps and 256 at 250 steps.
Each stream spans at most 1,472,000 draws. The existing mix function reserves
disjoint million-draw blocks. The second panel also stresses initial hidden
coordinates. All modes use the same streams, including both launch orders.

### Six phases on continuous streams

Use a rebuilt compiler. Run trace before scores to generate the additional
CPU comparator. Only run, reverse and controls require an allocated GPU.

```sh
b=scripts/benchmarks/pireus_lift_l4
d=$(mktemp -d)
MADAROS=/absolute/path/to/rebuilt/madaros "$b/generalize.sh" build "$d" --six-phase
for task in oracle trace scores run reverse controls; do
  "$b/generalize.sh" "$task" "$d" --six-phase >"$d/$task.txt" || break
done
awk -v phases=1 -f "$b/generalize_timing.awk" "$d/run.txt" "$d/reverse.txt"
```

The six phases start at windows 0, 64, 128, 131, 192 and 256. Offsets
are +128, +128, -128, -128, -128 and +128. Multiply noise by eight
from 64 through 191. Add 4096 to the final sample of each window in
131–138, 155–162 and 179–186. The first burst blocks the fourth clean
window of inversion. Session transfers must occur at 3, 139 and 259.
Use stream IDs starting at 7405568 with the same offsets as the grid.

G applies F's threshold and mean update in direct coordinates. The scores
command checks the B/D, C/E and F/G pairs after mapping both candidate and
committed states. The CSV reports the threshold available for the next
sample. CPU_known uses the noise schedule directly with thresholds 12 and
96. It is a comparator with advance information, not an optimality bound.
The trace command records F's mean threshold across unique CPU streams
after 0–499 updates at each scale change. It compares the complete
instrumented audit byte for byte with the original F reference.

### Matched burst and shift sweep

Use rebuilt Madaros. Only run, reverse and controls need a GPU allocation.
Use a fresh directory for each build.

```sh
set -e
b=scripts/benchmarks/pireus_lift_l4
d=$(mktemp -d)
MADAROS=/absolute/path/to/rebuilt/madaros "$b/gate_sweep.sh" build "$d"
"$b/gate_sweep.sh" oracle "$d"
"$b/gate_sweep.sh" scores "$d" >"$d/scores.csv"
for task in run reverse controls; do
  "$b/gate_sweep.sh" "$task" "$d" >"$d/$task.txt"
done
awk -v gates=1 -f "$b/generalize_timing.awk" "$d/run.txt" "$d/reverse.txt"
awk -v split_by=noise_amp -f "$b/gate_summary.awk" "$d/scores.csv"
```

Both gates run the direct G recurrence. The current gate rejects a window
on any absolute pre-update error above 1024. The robust gate fixes its
threshold at max(32,floor(6 M)) for the whole window, where M is the prior
Q8 mean absolute error. It rejects a crossing unless a strict majority
of observations exceed half this threshold on the same side of the
window-entry prediction. It caps contributions to M at max(16,floor(4 M)).
In window zero both limits are 1024 to initialize the scale. The prediction
rule uses the original error. A rejection restores the entire pre-window
state except the input cursor.

Each paired stream has a clean control, a spike train, a permanent step and
a temporary plateau. The first affected sample is the last one in window 64.
The spike train adds the offset to that sample in L consecutive windows.
The step continues indefinitely. The plateau lasts exactly L times the
window size in samples. Thus its first L audited windows match the step.
L is 1, 4, 16 or 64. Positive offsets are 64, 128, 256, 512 and 1024.
Use lane modulo 5 for amplitude index and floor(lane/5) modulo 4 for length
index. Stream ID is 7471104 + 512*panel + 256*(steps==250) + lane%256.
Panel 0 uses baseline noise and panel 1 uses eight times that noise.

Score each unique stream once per scenario. The summary supports split_by
values noise, amp, noise_amp, steps or len. The exposed interval is windows
64 through 63+L. EMA contamination is mean absolute deviation of committed
M from the paired clean run over this interval, including ordinary drift
when a rollback freezes M. Observed and latent RMSE pool samples from 64
through 64+L inclusive. Latent scoring removes injected spike and plateau
offsets but retains actual steps and noise. The CPU computes latent SSE
using pre-update predictions. GPU audit verifies observed SSE and boundary
states, not latent SSE. Following RMSE covers 65 through 64+L. Step RMSE
uses 65–68. Reports retain rejected windows. A transfer count includes
the return from a plateau. The first transfer is -1 if none occurred.

### Reversible provisional memory

The same direct-form G robust gate supports a fourth layer with
`--provisional`. Run from the repository root with a rebuilt compiler
and an allocated GPU for run, reverse, controls and check-prior.

```sh
set -e
b=scripts/benchmarks/pireus_lift_l4
d=$(mktemp -d)
MADAROS=/absolute/path/to/rebuilt/madaros "$b/gate_sweep.sh" build "$d" --provisional
"$b/gate_sweep.sh" oracle "$d" --provisional
"$b/gate_sweep.sh" canary "$d"
"$b/gate_sweep.sh" scores "$d" --provisional >"$d/recovery.csv"
awk -f "$b/provisional_summary.awk" "$d/recovery.csv"
for task in run reverse controls check-prior; do
  "$b/gate_sweep.sh" "$task" "$d" --provisional >"$d/$task.log"
done
awk -v gates=1 -f "$b/generalize_timing.awk" "$d/run.log" "$d/reverse.log"
```

The permanent session stays in a0. The previously unused a1 stores one
provisional displacement. Predictions use core + a0 + a1 + fast. Four
accepted same-direction windows transfer the rounded level minus a0 to
a1, replacing any previous displacement. A rejected window preserves both
coordinates. An accepted mean offset from the core within 16 units of a0
retires the displacement and clears fast correction and pending evidence.
The mean absolute error keeps adapting on accepted windows. No hypothesis
is promoted to permanent storage in this experiment.

The live ABI remains 88 bytes per lane. Audit word 6 is the permanent
session, 7 the displacement and 14 their sum. COMMITS counts changes in
that sum, including retirement. The host also checks the initial session
against every candidate and committed session. The additional canary
translates the initial session and all targets by 37 in scratch PTX and
uses a separately generated CPU reference. It is excluded from timing.

For plateaus, recovery window 1 starts immediately after the last-sample
return in window 64+L. The near and exact columns measure the first complete
window ending with effective level within 16 units of the initial session
and exactly equal to it, respectively. Output includes the fast correction.
Missing crossings use -1. RMSE intervals are the first complete window,
windows 1–4 and windows 5–16. The raw SSE columns use the same scoring
intervals for other scenarios, but only plateaus have a return event.

### Paired session and challenger

Use the rebuilt Madaros as above. Run the device stages on the L4.

```bash
set -e
b=scripts/benchmarks/pireus_lift_l4
d=$(mktemp -d)
MADAROS=/absolute/path/to/rebuilt/madaros "$b/gate_sweep.sh" build "$d" --dual
"$b/gate_sweep.sh" oracle "$d" --dual
for task in run reverse controls; do
  "$b/gate_sweep.sh" "$task" "$d" --dual >"$d/$task.log"
done
"$b/gate_sweep.sh" scores "$d" --dual >"$d/stats.csv"
awk -f "$b/dual_summary.awk" "$d/stats.csv"
awk -v dual=1 -f "$b/generalize_timing.awk" "$d/run.log" "$d/reverse.log"
```

Both frozen levels H0 (session) and H1 (alternative) predict the same
window before selection. The CPU accumulates both squared losses. PTX
computes SSE0 minus SSE1 as (H1 − H0) × (2 sum(y − core) − n(H0 + H1)).
The active level also has the usual online fast correction for delivered
predictions. Its squared error is reported separately in word 17.

For accepted windows with mean at least 32 units from both levels,
replace H1 with the rounded mean and activate it for the next window.
Otherwise choose the lower loss, ties to H0. Switching levels clears fast
state. Promote after 32 consecutive accepted H1 wins by swapping the
two levels. A rejected window preserves both levels, the fast state,
scale, loss difference (word 16) and count (word 15, zero for H0 and
one plus wins for H1). A new proposal starts at zero wins. The swap
retains the previous session until the next replacement. This is a
two-slot experiment with no immutable session guarantee across promotions.
The original four-layer policy remains available with --provisional.

Window indices are zero-based. For amplitude h in 64,128,256,512,1024
the levels are 0,h,0,h,2h starting at 0,80,144,224,288. Optional false
B plateaus start at 8 and 152 for 16 or 64 full windows. Last-sample
+4096 outliers at 95 and 245 test rollback. All scenarios share the same
1012 streams, noise scales and batch shapes. The scorer writes decisions.csv
in the run directory. Stats columns for A and B are SSE for the first,
first four and second through fourth windows after each return. The
summary pools by sample count. Near means the selected level at the end
of the first return window is within 16 units. Timing uses the same
84 synchronized groups per cell as the provisional experiment.
