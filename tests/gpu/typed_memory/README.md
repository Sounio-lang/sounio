# Unsigned GPU global memory and cast source regression

`unsigned_words.sio` copies a u32 slice to a separate u32 slice and zero-extends
it to u64. `unsigned_words64.sio` copies u64 and truncates it to u32. Both use the
public `kernel fn` path and retain the input element stride.

The regression has two causes: unsigned global loads/stores fell through to the
f32 opcode/register case in the PTX emitter; expression casts recorded i64 as
the source type regardless of the producing SSA value. The fix maps u32/u64
memory instructions explicitly and obtains the cast source type from that value.

## Execution

Use the repository's `bin/souc` resolver with an explicitly identified compiler
built from the source under test. On the project's cluster, compile and run only
inside the appropriate Slurm allocation; do not execute on the workspace pod.

```sh
bash tests/gpu/typed_memory/emit-gate.sh /path/to/emission-results
# NVIDIA worker with a C++23 compiler and libcuda.so.1:
CXX=g++ bash tests/gpu/typed_memory/device-gate.sh /path/to/device-results
```

The emission gate checks instructions and register classes; it does not launch a
GPU. The device gate requires a real CUDA driver/device and compiles its oracle
with C++23. It does not need CUDA SDK headers, nvcc, or Python. The two stages can
also run in separate allocations: transfer emitted PTX and the two C++ binaries,
then invoke each binary with the corresponding PTX path.

## Oracle and acceptance

The C++ oracle uses integer copies and explicit unsigned casts independently of
the Sounio compiler. Each kernel runs one block of 128 threads for n in
{0,1,31,32,33,127,128}, with three input rotations. Inputs exercise zero, narrow
boundaries, the sign bit, and all-ones values. Source and output allocations are
disjoint. A prefix/suffix guard surrounds each active region; the entire buffers
are checked, including inactive lanes and the unchanged source.

Mutants read the next element or omit a destination write. They must load and
execute, then fail with exit 2 and MISMATCH. A driver/JIT error (exit 1) does not
count as detection of either mutant. Successful execution returns 0. A control
compiler that emits floating opcodes for unsigned memory must fail the emission
gate; when its invalid PTX is tested directly, preserve the driver's diagnostic.

This qualifies global memory and these integer casts for the recorded device
and launch configuration. It does not qualify shared memory, the predicated IR
variants independently, cross-thread synchronization, carry propagation,
multi-block addressing, MPI, a second GPU vendor or application integration.

For separate CPU compilation and GPU execution, compile `driver.cpp` with
`-std=c++23` into executables named `driver32` and `driver64` (the latter with
`-DTEST_U64`). Set `SOUNIO_TYPED_MEMORY_DRIVER_DIR` to their directory when running
`device-gate.sh`; it copies those artifacts instead of invoking a compiler on the
GPU node. Record and verify their SHA256 hashes and compiler provenance across
the transfer. This option changes compilation placement only; all device tests
and mutation checks still execute.
