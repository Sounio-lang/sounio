# Symmetric integer lifting on NVIDIA L4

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
