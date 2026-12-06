#!/usr/bin/env bash
# ADR-028 D-21: exercise the real CLI on a nonempty SOIR v6 sectioned
# module, not an empty shadow image or the old LSOI stream. Keep the existing
# calls/lets positive, unsupported layout/ABI negatives, and --ir-dump control.
# The body mutation is rechecksummed to exercise decode/re-encode comparison;
# the digest mutation must instead be refused by the decoder.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
TAG="madaros_ir_roundtrip_gate"
fail() { echo "$TAG: FAIL $*" >&2; exit 1; }

RAW="${MADAROS_RAW_BIN:-${SOUNIO_MADAROS_BIN:-}}"
[[ -n "$RAW" && -x "$RAW" ]] || { echo "$TAG: set MADAROS_RAW_BIN to a Madaros ELF" >&2; exit 2; }
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT/stdlib}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/sounio-ir-roundtrip.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

raw() (  # same stack reservation as bin/madaros
  ulimit -s "${MADAROS_STACK_KB:-524288}" 2>/dev/null || ulimit -s unlimited 2>/dev/null || true
  exec timeout 300 "$RAW" "$@"
)

expect_ok() {  # <mode> <file>
  local rc=0
  raw "$1" "$2" >"$WORK/out" 2>&1 || rc=$?
  if [[ $rc -ne 0 ]]; then tail -n 20 "$WORK/out" >&2; fail "$1 $2 exited $rc, expected 0"; fi
  if [[ "$1" == "--ir-roundtrip" ]]; then
    grep -Eq '^ir-roundtrip: OK bytes=[1-9][0-9]* functions=[1-9][0-9]* format=SOIR-v6 sections=2 instructions=[1-9][0-9]*$' "$WORK/out" || { tail -n 20 "$WORK/out" >&2; fail "$1 $2 printed no nonempty sectioned success receipt"; }
  fi
  echo "$TAG: PASS $1 $2: $(grep -m1 '^ir-' "$WORK/out")"
}

expect_refused() {  # <mode> <file>
  local rc=0
  raw "$1" "$2" >"$WORK/out" 2>&1 || rc=$?
  if [[ $rc -eq 0 ]] || grep -q "^ir-roundtrip: OK\|^ir-dump: bytes=" "$WORK/out"; then
    tail -n 20 "$WORK/out" >&2
    fail "$1 $2 exited $rc and/or claimed success; SOIR cannot represent this program"
  fi
  grep -q "SOIR v6 cannot represent" "$WORK/out" || { tail -n 20 "$WORK/out" >&2; fail "$1 $2 refused without naming what SOIR cannot represent"; }
  echo "$TAG: PASS $1 $2 refused (rc=$rc): $(grep -m1 'SOIR v6 cannot represent' "$WORK/out")"
}

expect_ok --ir-roundtrip tests/fixtures/soir/v2_representable.sio
expect_ok --ir-dump tests/fixtures/soir/v2_representable.sio
expect_ok --ir-roundtrip tests/fixtures/soir/v6_calls_and_lets.sio
expect_ok --ir-dump tests/fixtures/soir/v6_calls_and_lets.sio
# Mutation: with one encoded byte flipped the decode must report a mismatch.
rc=0
SOUNIO_SABOTAGE_IR_ROUNDTRIP=1 raw --ir-roundtrip tests/fixtures/soir/v2_representable.sio >"$WORK/out" 2>&1 || rc=$?
if [[ $rc -eq 0 ]] || grep -q "^ir-roundtrip: OK" "$WORK/out" || ! grep -q "the decoded module re-encodes differently" "$WORK/out"; then
  tail -n 20 "$WORK/out" >&2
  fail "sabotaged image (instruction immediate flipped with fresh digest) was not caught by the round trip (rc=$rc)"
fi
echo "$TAG: PASS mutation: flipped instruction immediate caught (rc=$rc): $(grep -m1 're-encodes differently' "$WORK/out")"

rc=0
SOUNIO_SABOTAGE_IR_ROUNDTRIP=checksum raw --ir-roundtrip tests/fixtures/soir/v2_representable.sio >"$WORK/out" 2>&1 || rc=$?
if [[ $rc -eq 0 ]] || grep -q "^ir-roundtrip: OK" "$WORK/out" || ! grep -q "section digest mismatch" "$WORK/out"; then
  tail -n 20 "$WORK/out" >&2
  fail "bad section digest was not caught by the reader (rc=$rc)"
fi
echo "$TAG: PASS mutation: invalid section checksum refused (rc=$rc)"

expect_refused --ir-roundtrip tests/fixtures/soir/globals_extern_call.sio
expect_refused --ir-dump tests/fixtures/soir/globals_extern_call.sio
expect_refused --ir-roundtrip tests/fixtures/soir/int_calls_roundtrip.sio
# The wide-integer call ABI (IrFunction wide_param_limbs / wide_return_bits) is
# not in SOIR v6. The refusal must NAME it: these functions also carry other
# fields the preflight refuses (a named return type), or trip the writer's
# limits, and a refusal for that incidental reason would not survive a fix to it.
expect_refused_named() {  # <mode> <file> <needle>
  expect_refused "$1" "$2"
  grep -q "SOIR v6 cannot represent .*$3" "$WORK/out" || { tail -n 20 "$WORK/out" >&2; fail "$1 $2 refused, but not for $3"; }
}
expect_refused_named --ir-roundtrip tests/fixtures/soir/wide_param_word_return.sio wide_param_limbs
expect_refused_named --ir-dump tests/fixtures/soir/wide_param_word_return.sio wide_param_limbs
expect_refused_named --ir-roundtrip tests/fixtures/soir/wide_param_unit_return.sio wide_param_limbs
expect_refused_named --ir-roundtrip tests/fixtures/soir/wide_return.sio wide_return_bits
expect_refused_named --ir-dump tests/fixtures/soir/wide_return.sio wide_return_bits
echo "MADAROS_IR_ROUNDTRIP_GATE_OK"
