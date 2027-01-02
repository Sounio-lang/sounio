# Carry-word arithmetic and constant shifts

This package exercises public `kernel fn` lowering. `carry_word.sio` accepts
three u32 words, widens them separately, and splits their u64 sum into a radix
2^16 digit and carry. Threads are independent; this is not a multiword merge or
a propagation algorithm.

The C++23 oracle uses division/remainder by 65536 instead of the kernel's
mask/right-shift. It covers canonical digit boundaries and additional full-u32
stress inputs. The latter test the arithmetic primitive beyond the normalized
digit invariant; they are not asserted to be valid normalized accumulator states.

`bits_u32/u64` exercise logical right shift, left shift and XOR. `bits_i32/i64`
exercise arithmetic right shift, including negative inputs. Counts include zero,
16, and the last in-range bit; the 64-bit fixtures also cross the 31/32 boundary.
The driver checks source preservation, output guards and inactive lanes.

## Contract

- Matching integer operand types retain their width/signedness through HLIR.
- `>>` uses the shifted value's signedness, independently of the count's type.
- This first GPU shift subset accepts literal integer counts in [0, width).
- Dynamic and out-of-range counts are explicitly refused. They are not silently
  narrowed, masked or assigned a new language-wide meaning. See NUM-005 in
  `docs/spec/2026-10/05-numerics-units-and-algebra.md`.
- Constant-count shift materialization is currently PTX-only. Other public GPU
  targets must refuse this construct before writing an artifact.
- Unsupported binary operators must refuse compilation instead of becoming ADD.
  The integer remainder fixture is a positive control for the existing division, multiplication and subtraction lowering.

PTX instruction semantics: https://docs.nvidia.com/cuda/parallel-thread-execution/#logic-and-shift-instructions-shr

## Reproduction

Identify a compiler built from the sources under test through the canonical
`bin/souc` resolver. Compile/run on the project's Slurm workers, not the workspace.
The driver uses libcuda.so.1 and needs no CUDA SDK or Python. It can be compiled
on a CPU worker and transferred to the GPU worker with verified SHA256 hashes.

```sh
c++ -std=c++23 -O2 -Wall -Wextra -Werror tests/gpu/carry_word/driver.cpp -ldl -o driver
./bin/souc check tests/gpu/carry_word/carry_word.sio
./bin/souc build tests/gpu/carry_word/carry_word.sio --backend gpu --gpu-target cuda-sm80 -o carry.ptx
./driver carry.ptx carry
# Analogously: bits_u32.sio -> u32 mode, bits_i64.sio -> i64 mode, etc.
```

All positive driver modes return 0 only after exact buffer checks. Mismatch is
exit 2; a driver/JIT/launch failure is exit 1 and never counts as successful
mutation detection. Refusal fixtures must type-check but fail GPU compilation
without creating the requested output. Run `carry_word.sio` with Metal/all targets
as additional refusal checks.

Numerical negative controls replace mask 65535 with 65534, shift 16 with 15, or
omit the incoming carry addend. Each must compile, execute and return mismatch.
The historical control compiler emitted ADD for both mask
and shift. The current baseline already supports bitwise operators.

No full-bank carry chain, shared-memory synchronization, prefix scan, MPI, HIP,
callback integration, benchmark or global compiler correctness claim
follows from these fixtures.
