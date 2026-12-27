<!-- docs:meta
topic_id: repo.docs.guide.persistent-services
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.persistent-services
-->

# Persistent services and binary32 leave-one-out

A single positive binary32 subnormal disappears when added to 1.0 and
rounded to binary32. Can we still recover it by removing 1.0? Run the
[native example](../../examples/fpga/hr108_leave_one_out.sio). It checks
256 such cases, including the raw low limb, the rounded result and reset.

For [current-source checks](../evidence/hr-c4/README.md), use the raw
Madaros ELF built from your checkout. From the repository root on Linux
x86-64 with Python 3.10+, Bash and a C++17 compiler with UBSan, run

```bash
export MADAROS_RAW_BIN=/absolute/path/to/rebuilt/madaros
bash scripts/ci/hr108_gate.sh --source-only
```

This runs the host checks against the current compiler. The emitted
accumulator still has to match the HR10.6 kernel hash. For historical
verification, select the [HR10.5 gen2 compiler](../evidence/hr108.json)
in a checkout with a valid fixed-point receipt and omit the option.

```bash
export MADAROS_RAW_BIN=/absolute/path/to/gen2/madaros
bash scripts/ci/hr108_gate.sh
```

This verifies the pinned compiler, runs two native programs, compares the
wrapper and both raw emission routes for two tops, and runs the generated
C++ on the CPU. Expect HR108_LOCAL_PASS. No accelerator is accessed.

## Choose an interface

| Example | State owner | Use |
|---|---|---|
| [Independent streams](../../examples/fpga/hr101_explicit_state.sio) | Native caller | Raw insert, remove and query on separate arrays |
| [Counter](../../examples/fpga/hr102_counter.sio) | Caller or CU | Minimal general-purpose persistent declaration |
| [Exact reduction](../../examples/fpga/hr102_accumulator.sio) | Caller or CU | Standalone FPGA source with explicit integer operations |
| [Leave-one-out](../../examples/fpga/hr108_leave_one_out.sio) | Checked native session | Validate membership before removing a word |

The counter uses the same declaration form as the reduction.

```sounio
@persistent
pub fn count(s: &![i64; 1], step: i64, out: &![i64; 1]) with Mut, Panic {
    if step == 0 {
        out[0] = s[0]
    } else if step < 0 {
        s[0] = 0
    } else {
        s[0] = s[0] + step
    }
}
```

### Language contract, version 1

Declare one concrete, unit-returning function in the input module. The
first argument must be a mutable i64 array reference of literal length
1–16. An optional i64 event can be followed by one disjoint mutable i64
output array of length 1–16. Declare Mut, with Panic and Div as needed.
Keep arithmetic in range. Scalar locals, conditionals, bounded indexing
and half-open loops from zero to a positive literal up to 4,096 are supported.
The checker allows 128 simultaneous bindings. See the
[body restrictions](../../stdlib/hardware/README.md#hr102-checked-persistent-services)
and [negative cases](../../scripts/ci/hr102_persistent.py).

| Diagnostic | Check |
|---|---|
| E421 | Attribute placement, duplication, arguments or generic declaration |
| E422 | Missing or invalid first state vector |
| E423 | Signature, bounds, alias or state escape inside the body |
| E424 | Effects, calls, recursion, inversion or task capture |
| E425 | Clock, schedule, replication or multiple tops |
| E426 | Unsupported target, certificate request or imported FPGA top |

Passing the same array as two mutable arguments is independently rejected
by the borrow checker (E038). The annotation chooses storage. The body
defines the operations. Numerical attributes alone do not establish the
correctness of a new service.

| Target or mode | Behavior |
|---|---|
| Native, default or native-auto | Caller supplies initialized state across calls. Independent arrays give independent sessions. |
| fpga-u250 | The emitter consumes the checked declaration and gives each CU one zero-initialized, partitioned static array. |
| GPU, LLVM target, Wasm, persistent Lean certificate | Rejected. The separate Lean specification has its own audit. |
| Existing batch kernels | Keep their original lowering. No persistent service is selected implicitly. |

To emit the physical service source, run in Bash with the same compiler.

```bash
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
source scripts/lib/resolve_souc.sh
"$SOUC_BIN" compile examples/fpga/hr102_accumulator.sio -t fpga-u250 -o hr9.cpp
```

The top retains the HR9 ABI, `void hr9(int64_t event, int64_t *out)`.
The static state disappears from the public argument list. Use a 16-word
output buffer. Only QUERY writes it. Each word is a signed 64-bit container.

## Protocol and limits

| Command | Value | Effect |
|---|---|---|
| INSERT | unsigned binary32 bits | Add one observation |
| REMOVE | 2³² + bits | Subtract one live occurrence |
| QUERY | 2³³ | Copy 15 coordinates and one rounded result without modifying state |
| RESET | 3 × 2³² | Clear the state |

Raw reserved commands are inert. Checked sessions reject them. Limit each
session to 4,096 live words and retain exact membership including signed
zeros, duplicates and NaN payloads. Equal sums do not imply equal inventories.
Raw updates traverse fixed-width state. Checked membership lookup for REMOVE
is linear in the inventory size.

Slots 0–9 are uncarried signed limbs in radix 2³² and units of 2⁻¹⁴⁹.
Slot 9 is headroom. Slots 10–14 count NaNs, +∞, −∞, −0 and all other
finite words. Slot 15 of the output holds binary32 bits rounded to nearest,
ties to even. NaNs or opposing infinities yield 0x7fc00000. One infinity
sign dominates finite inputs. An exact zero is negative only for a nonempty
collection of exclusively negative zeros.

### Exclusive device sessions

On XRT 2.23, use the [registered handle example](../../tests/hardware/hr107_session.cpp)
in preference to the older BDF-only snippet in the hardware README.
Acquire the FPGA exclusively, load the intended image, verify its UUID,
register its metadata on the same device handle passed to XrtSession and use
one stable lease inode. Opening clears state. Use one ordered queue bound to
hr9_1. On ambiguous completion, block retries. A checked session can fence,
reset and replay its confirmed inventory. Otherwise close and start empty.
Power loss, image reload (even with the same UUID) or CU replacement
invalidate the session. Driver calls can block. State is volatile.

## What Landauer would require

See the [HR11.0 Lean results](../evidence/hr110.md) for exact equivalence
classes of command traces, retained snapshots and the subnormal example.

For a retained word x on valid states, addition by its exact delta is
injective and removal undoes it. This is a partial bijection between valid
domains. Forgetting x, discarding the inventory, overwriting an output
buffer and clearing scratch memory change what information is accessible.
A reversible implementation must also account for intermediate storage
and its cleanup, as in [Bennett's construction](https://www.cs.princeton.edu/courses/archive/fall04/cos576/papers/bennett73.html).

The [host test of the emitted C++](../../tests/hardware/hr108_information.cpp)
enumerates 256 equiprobable choices of subnormal bits 1 through 256.

| Observation | Distinct values | Shannon entropy under this distribution |
|---|---:|---:|
| Initial snapshots | 256 | 8 bits |
| Snapshots after adding 1.0 | 256 | 8 bits |
| Rounded word alone after adding 1.0 | 1 | 0 bits |
| Snapshots after removing 1.0 | 256 | 8 bits |
| Snapshots after RESET | 1 | 0 bits |

Reading only the rounded word hides eight bits. QUERY still preserves the
state. RESET merges the 256 logical states. The test keeps copies of the
inputs and outputs, so the eight bits are not lost from the whole experiment.

For an ideal symmetric memory at equilibrium with an isothermal bath,
perfectly resetting eight independent fair bits without useful side information
has a mean heat lower bound of 8 k_B T ln 2, about 2.30 × 10⁻²⁰ J at 300 K.
See [Bérut et al.](https://arxiv.org/abs/1503.06537) and the
[NIST value of k_B](https://www.nist.gov/si-redefinition/meet-constants).
This hypothetical scale is neither a U250 energy estimate nor a bound
obtained by multiplying the register count by k_B T ln 2.

A follow-up FPGA study could alternate matched workloads with randomized
and known initial states, control clock, transfer count, thermal conditions
and idle activity, and integrate calibrated rail power over repeated blocks
with uncertainty estimates. That measures engineering energy. Testing
the thermodynamic bound itself would require a characterized memory,
a specified bath, information accounting including retained correlations,
and heat measurements over controlled erasure cycles approaching the
quasistatic regime. HR10.7 obtained timing and functional evidence only.

## Reproduce the evidence

See [HR10.6 RTL](../evidence/hr106.md), [HR10.7 hardware](../evidence/hr107.md)
and the [HR10.8 receipt](../evidence/hr108.json). Given the original archive
parent D containing hr10.6 and hr10.7, run

```bash
bash scripts/ci/hr108_gate.sh "$D"
```

HR108_ARCHIVE_REPLAY_PASS checks the exact archived runs. It verifies both
checksum lists, compares fresh emission with the embedded XO source, decodes
XSIM buffers, and recomputes the routed and hardware reports. The receipt
records plan fields reconstructed from the emitted declaration and interface.
The in-memory typed AST was consumed during compilation. The receipt pins
these particular artifacts. A fresh link may legitimately produce a new UUID
and requires a separate receipt. For a new run follow the HR10.6 procedure,
then use a fresh build directory containing hr9.cpp and the files in
[scripts/ci/hr107](../../scripts/ci/hr107). Generate input.sha256 over
hr9.cpp, link.sh, constrain.tcl and report.tcl before running bash link.sh.
Review timing before scheduling the exclusive board replay.

For deeper checks, run hr102_persistent_gate.sh, hr103_persistent_hls_gate.sh
and hr104_session_gate.sh under scripts/ci with the same compiler environment
and optional `--corpus "$D/hr10.7/test/cases.jsonl.gz"`. The separate
hr104_lean_gate.sh verifies the specification and axiom inventory. Neither
that proof nor the measured results certify arbitrary compiler output,
a physical energy bound or an initiation interval of one between commands.
