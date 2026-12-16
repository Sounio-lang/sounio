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
Two state arrays represent two sessions. The FPGA adapter described below owns one zero-initialized state per compute
unit. Lean certificates for persistent services remain unavailable.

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

## HR10.3 persistent HLS emission

With the current-source Madaros selected, compile the standalone accumulator
from the repository root.

```sh
./bin/souc compile examples/fpga/hr102_accumulator.sio -t fpga-u250 -o hr9.cpp
```

The compiler consumes the checked function before releasing the module
closure. It emits a private explicit-state core and one public C linkage
adapter. Only the annotated function in the input module can be the top.
The original first parameter becomes a partitioned static array initialized
to zero. The next parameter, if present, is the AXI-Lite scalar `event`.
The optional last parameter becomes the AXI master `out`, with its declared
depth. The HR9 interface is `void hr9(int64_t event, int64_t *out)`.

Use one exclusive compute unit for a session. Reset and query it at session
start. Do not assume re-opening a host handle clears the device state.
For HR9, only QUERY writes the output. The caller remains responsible for
valid removals and capacity. The HLS profile assumes defined signed 64-bit
arithmetic, in-range shifts, and nonzero divisors. Explicit local types must be `i64` or `bool`.
Value-producing branches must each contain one expression. Unsupported forms are rejected before
publication. The clock in the header records the requested frequency. Set
the synthesis constraint separately and check timing in the tool reports.

Run `bash scripts/ci/hr103_persistent_hls_gate.sh` with `MADAROS_RAW_BIN` set.
The gate compiles the emitted units as C++14 and runs them on the host. It
supports the same optional `--corpus` as HR10.1. No Vitis installation,
bitstream or historical generated source is required.

## HR10.4 checked sessions

Use `hardware::f32_session` for synchronous native calls. Open an independent
session with `f32_session_open()`, pass it by `&!` to `f32_session_send` and
`f32_session_close`, and inspect the status before consuming a QUERY. Only
QUERY writes the 16 output words. A closed session rejects commands. The
inventory stores up to 4096 exact bit patterns, including NaN payloads and
signed zeros. INSERT costs O(1), REMOVE uses O(n) lookup and swap deletion.
The Sounio array occupies 32 KiB. The raw HR10.1 interface remains available.

For an external queue use the C++17 adapter in `tools/fpga/f32_xrt.hpp`.
The caller supplies a stable existing lease file shared by all clients of
the CU, the device BDF and the expected UUID of an already loaded image.

```cpp
using namespace sounio::f32;
XrtSession s(lease_path, Inventory::checked, Millis(5000), bdf, uuid);
s.send(0x3f800000);
auto snapshot = s.send(query).value();
s.send(remove_bit + 0x3f800000);
s.close();
```

The adapter takes a nonblocking file lock, opens an exclusive XRT context
and binds to `hr9:{hr9_1}`. Never replace the lease inode or share a session
across fork. Opening always runs RESET and checks an empty QUERY. A mutex
serializes dispatch and acknowledgement. Each transfer seeds the buffer
with sentinels. QUERY checks all 15 raw coordinates against a host shadow
and checks that the high half of word 16 is zero. The low 32 bits are
compared with independent rounding oracles in tests only. A matching sum
cannot establish membership. For example, {1,3} and {2,2} in subnormal
units have identical raw snapshots.

* `Inventory::checked` reserves 16 KiB for live words. It validates membership
  before dispatch and commits the inventory only after success.
* `Inventory::caller_owned` uses constant host storage. It checks capacity and
  empty removals. The caller must establish exact membership on every REMOVE.
  Reserved commands are rejected in both modes.

A transport error, missed deadline or bad snapshot leaves the session
uncertain. All sends, including RESET, are blocked. Never blindly retry.
For a checked session on the same intact device, `recover()` fences any
outstanding run, verifies RESET, replays the last confirmed multiset in
O(n) transfers and checks a final QUERY. Failure leaves the session
uncertain. Otherwise close and reopen empty. Close also applies to external
inventory after uncertainty, power loss, reload (including the same UUID)
or CU replacement. Report such events to the owner even when the UUID
appears unchanged. No state is durable. The timeout covers one exchange.
Polling bounds the wait for run completion assuming responsive driver calls.
Buffer sync, driver calls and teardown can block.

Run `bash scripts/ci/hr104_session_gate.sh` with current `MADAROS_RAW_BIN`
and optionally `--corpus PATH` and `XRT_INCLUDE=/opt/xilinx/xrt/include`.
It runs native Sounio, injects host queue faults over fresh HR10.3 C++
and replays two independent tops under UBSan. XRT validation is compile-only.
Run `bash scripts/ci/hr104_lean_gate.sh` for the isolated proof audit.
`formal/SCPersistentF32.lean` proves the trace laws over exact integers
with valid membership and capacity, plus fragment, counter and carry bounds.
Recovery assumes a successful fence. Finite rounding is a parameter.
Compiler refinement, device execution and the XRT runtime remain outside
these proofs.
