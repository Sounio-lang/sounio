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
