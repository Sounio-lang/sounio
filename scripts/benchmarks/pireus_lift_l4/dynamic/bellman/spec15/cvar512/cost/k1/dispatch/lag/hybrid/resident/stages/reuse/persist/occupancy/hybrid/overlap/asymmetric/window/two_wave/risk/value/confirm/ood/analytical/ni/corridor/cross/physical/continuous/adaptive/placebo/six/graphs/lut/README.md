# GP2 lookup and warp reduction experiment

The [design](design.md) freezes a 2 × 2 factorial within GP2. The
[previous host](../README.md) supplies the capture, timing, worker
and rollback contracts. Raw arm order is D0, GP2, LUT, Warp, Both, D5.
D0 and D5 are direct controls at priorities 0 and −5. GP2 and all
three modifications use graph replay, early submission and priority −2.
Other graph nodes run at zero. No probe change applies to either direct
control. The unchanged GP2 and D0 are the in-job references for effects
and the B → B cost bound respectively.

## Reproduction

Use an empty directory. Set d to this source directory, m to the
original job 48722 build with graphs.cpp, u to the job 47527 build
containing Publish.ptx and ProbeTime.ptx and NVIDIA to a CUDA toolchain
with bin/ptxas and include/cuda.h. The source PTX must reassemble to the
original cubin digests. The submission path uses slurm-live and worker
scratch access. The optional --reuse-generator flag is for overlapping
host builds with panel generation after compiling the new generator.

```bash
set -e
bash "$d/build.sh" "$m" "$u"
bash "$d/panels.sh"
bash "$d/freeze.sh"
bash "$d/submit.sh"
slurm-live sacct -X -j"$(cat jobid)" -o State,Elapsed,ExitCode
# After successful completion
bash "$d/collect.sh"
```

The archived analysis can be rerun from the lut receipt directory
with its parent receipts and source tree present.

```bash
OPENBLAS_NUM_THREADS=1 python3 -B "$d/report.py"
python3 -B "$d/plot.py"
```

## Equivalence boundary

emit.py checks the 38 ordered Q16 points against the fixed policy,
preserves first-minimum tie breaking and compares a 645-byte table
with the CPU distance decision for every pair. The index is 129 times
the number of nonempty warps plus votes. For h nonempty warps the
possible votes are h through 32h inclusive, including zero when h
is zero. Thus 315 cells are reachable. This bound covers the current
128-lane probe with four warps, 65536 decisions and zero hysteresis
band. Rebuild and revalidate if those assumptions or policy change.

Warp uses ballot and population count instead of one global atomic per
vote. Each warp leader stores its count for the output audit and in a
four-word shared array. Thread zero sums the shared counts and counts
nonempty warps after a block barrier. Both combines these transformations.
The separate GPU preflight enumerates all ordered 33^4 count tuples,
one CTA each, using contiguous low-lane masks. It runs the same reduction
and both lookup fragments, checking every count, votes, hits and both
routes against the CPU. It does not enumerate all 2^128 masks. Real
prefix audits independently exercise the actual probe with natural
lane layouts.

## Timing and interpretation

Event intervals include the current probe, graph replay, worker and any
D recovery. Capture and upload are outside steady-state timing. The
previous Value-only selection, input transfers and snapshot restoration
are excluded. Two warmups precede twelve alternating order rotations.
Prefix audits poison outputs and compare the GPU with CPU state, traces,
metadata and exact probe counts. Full 250-step natural and forced checks
cover selective rollback. Three separate diagnostic replays per D case
time publication relative to the earliest active worker CTA and record
cancellation counts as in the previous receipt. The diagnostic probe
has a 128-register cap inherited from the reference. The uninstrumented
probe runs without that cap. Stage times do not decompose primary
throughput exactly.

The report preserves within-sequence pairing across all arms. Negative
latency or publication effects are earlier. Positive throughput effects
are faster. The bootstrap resamples complete sequence IDs, with 32 draws
per family and 20,000 draws total per interval. Marginal intervals have
no multiplicity adjustment. A perfect cancellation count describes the
diagnostic replays only.
