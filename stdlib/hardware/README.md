# stdlib/hardware

Hardware interface.

## Explicit binary32 state (HR10.1)

`hardware::reversible_f32::f32_step` takes a caller-owned `&![i64; 15]`, an
`i64` command and a separate `&![i64; 16]` output. Start each stream with
zeroes. Keep its state alive across calls and serialize updates to that state.

| Command | Operation |
| --- | --- |
| `bits` in 0 through 4294967295 | Insert a binary32 bit pattern |
| `F32_REMOVE + bits` | Remove one live occurrence of that exact pattern |
| `F32_QUERY` | Copy all 15 coordinates and the rounded binary32 bits to output |
| `F32_RESET` | Clear the state, discarding all observations |
| All other commands | Leave state and output unchanged |

Only queries write output. The first ten coordinates hold signed, uncarried
radix-2^32 limbs in units of 2^-149. The last five count NaNs, positive
infinities, negative infinities, negative zeros and remaining finite values.
Projection uses round-to-nearest, ties-to-even. A query never feeds the
rounded value back into the state.

The caller must track membership, including duplicate observations and signed zero,
and limit the live collection to 4096 elements. Different collections can have
identical coordinates. This interface cannot validate arbitrary removals.

See [the two-stream example](../../examples/fpga/hr101_explicit_state.sio).
Run `bash scripts/ci/hr101_explicit_state_gate.sh` from the repository root.
Pass `--corpus /path/to/cases.jsonl.gz` to include the archived HR7/HR9 cases.
This stage tests native Sounio execution. FPGA storage across invocations is
outside its scope.

## HR10.2 checked persistent services

The current-source Madaros accepts `@persistent` on a concrete function.
The annotation is stored on that declaration, separately from numerical
attributes. Native calls still pass caller-owned, zero-initialized state.
Two state arrays represent two sessions. The compiler rejects FPGA output
and Lean certificates for a persistent service until typed emission exists.

The first parameter is `&![i64; N]` with a literal length from 1 through 16.
An optional `i64` event may be followed by one disjoint mutable output vector
with the same length limits. Functions return unit and declare `Mut`, optionally
with `Panic` and `Div`. Only one service is allowed per compilation. Each module
accepts up to 1,024 spatial or persistent declarations combined.

The initial body subset includes scalar locals, integer arithmetic, conditionals
and half-open loops of the form `for i in 0..K` for literal K from 1 through
4,096. Index vectors with an in-range literal or a bounded loop variable.
The checker tracks up to 128 simultaneous bindings, prohibits shadowing and
rejects calls, address-taking, escapes, task capture, unsupported schedules and
replication. These restrictions keep the body closed until helper contracts
are available. The checker makes no inference about QUERY or RESET semantics.

See the [counter](../../examples/fpga/hr102_counter.sio) and the independent
[integer accumulator](../../examples/fpga/hr102_accumulator.sio). The latter
checks equivalence to HR10.1 without relying on a privileged helper name.
With `MADAROS_RAW_BIN` set to the rebuilt compiler, run
`bash scripts/ci/hr102_persistent_gate.sh`. Add `--corpus /path/to/cases.jsonl.gz`
for the archived corpus. The gate exercises both raw compiler entry points.
