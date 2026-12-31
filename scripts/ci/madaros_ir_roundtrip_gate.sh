#!/usr/bin/env bash
# ADR-028 D-21: exercise the real CLI on a nonempty SOIR v6 sectioned
# module, not an empty shadow image or the old LSOI stream. Keep the existing
# calls/lets positive, unsupported layout/ABI negatives, and --ir-dump control.
# The body mutation is rechecksummed to exercise decode/re-encode comparison;
# the digest mutation must instead be refused by the decoder.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source scripts/lib/classify_compile.sh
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
  if ! sounio_expect_refusal "$rc" "$WORK/out" "" "SOIR v6 cannot represent" || grep -q "^ir-roundtrip: OK\|^ir-dump: bytes=" "$WORK/out"; then
    tail -n 20 "$WORK/out" >&2
    fail "$1 $2 exited $rc and/or claimed success; SOIR cannot represent this program"
  fi
  echo "$TAG: PASS $1 $2 refused (rc=$rc): $(grep -m1 'SOIR v6 cannot represent' "$WORK/out")"
}

expect_ok --ir-roundtrip tests/fixtures/soir/v2_representable.sio
expect_ok --ir-dump tests/fixtures/soir/v2_representable.sio
expect_ok --ir-roundtrip tests/fixtures/soir/v6_calls_and_lets.sio
expect_ok --ir-dump tests/fixtures/soir/v6_calls_and_lets.sio
# Mutation: with one encoded byte flipped the decode must report a mismatch.
rc=0
SOUNIO_SABOTAGE_IR_ROUNDTRIP=1 raw --ir-roundtrip tests/fixtures/soir/v2_representable.sio >"$WORK/out" 2>&1 || rc=$?
if ! sounio_expect_refusal "$rc" "$WORK/out" "" "the decoded module re-encodes differently" || grep -q "^ir-roundtrip: OK" "$WORK/out"; then
  tail -n 20 "$WORK/out" >&2
  fail "sabotaged image (instruction immediate flipped with fresh digest) was not caught by the round trip (rc=$rc)"
fi
echo "$TAG: PASS mutation: flipped instruction immediate caught (rc=$rc): $(grep -m1 're-encodes differently' "$WORK/out")"

rc=0
SOUNIO_SABOTAGE_IR_ROUNDTRIP=checksum raw --ir-roundtrip tests/fixtures/soir/v2_representable.sio >"$WORK/out" 2>&1 || rc=$?
if ! sounio_expect_refusal "$rc" "$WORK/out" "" "section digest mismatch" || grep -q "^ir-roundtrip: OK" "$WORK/out"; then
  tail -n 20 "$WORK/out" >&2
  fail "bad section digest was not caught by the reader (rc=$rc)"
fi
echo "$TAG: PASS mutation: invalid section checksum refused (rc=$rc)"

# Validate the actual binary file, not just the textual dump receipt.
dump_fixture=tests/fixtures/soir/v6_dump_with_string.sio
raw --ir-dump "$dump_fixture" -o "$WORK/dump.soir" >"$WORK/dump.log" 2>&1 || {
  cat "$WORK/dump.log" >&2
  fail "could not write sectioned dump"
}
[[ -s "$WORK/dump.soir" ]] || fail "--ir-dump -o produced no file"
dump_size="$(wc -c <"$WORK/dump.soir")"
grep -Eq "^ir-dump: bytes=$dump_size functions=[1-9][0-9]* strings=1 format=SOIR-v6 sections=2$" "$WORK/dump.log" ||
  fail "dump summary does not match the file"
[[ "$(od -An -tx1 -N 5 "$WORK/dump.soir" | tr -d ' \n')" == 534f495206 ]] || fail "dump file lacks SOIR v6 magic"
raw --ir-dump "$dump_fixture" --output "$WORK/dump-repeat.soir" >"$WORK/out" 2>&1
cmp -s "$WORK/dump.soir" "$WORK/dump-repeat.soir" || fail "repeated dump bytes differ"
raw --native-v2-compile tests/fixtures/soir/v6_dump_reader.sio -o "$WORK/reader" >"$WORK/out" 2>&1 || {
  cat "$WORK/out" >&2
  fail "could not compile dump reader"
}
chmod +x "$WORK/reader"
(cd "$WORK" && timeout 30 ./reader) >"$WORK/out" 2>&1 || {
  cat "$WORK/out" >&2
  fail "the SOIR v6 decoder rejected the dump or lost its data"
}
grep -Fxq SOIR_D21_DUMP_FILE_PASS "$WORK/out" || fail "dump reader did not print its success marker"
echo "$TAG: PASS on-disk SOIR v6 dump decodes and re-encodes byte-for-byte"

rc=0
raw --ir-dump tests/fixtures/soir/globals_extern_call.sio -o "$WORK/refused.soir" >"$WORK/out" 2>&1 || rc=$?
[[ "$rc" == 1 && ! -e "$WORK/refused.soir" ]] || fail "unrepresentable IR did not refuse before output"
sounio_expect_refusal "$rc" "$WORK/out" "$WORK/refused.soir" "module BSS globals" || fail "diagnostic did not identify unsupported BSS"

rc=0
raw --ir-dump "$dump_fixture" -o "$WORK/nonexistent/out.soir" >"$WORK/out" 2>&1 || rc=$?
[[ "$rc" == 1 ]] || fail "dump reported success at an unwritable path"
sounio_expect_refusal "$rc" "$WORK/out" "$WORK/nonexistent/out.soir" "could not write sectioned SOIR v6" || fail "missing dump I/O failure diagnostic"

rc=0
raw --ir-dump "$dump_fixture" -o >"$WORK/out" 2>&1 || rc=$?
[[ "$rc" == 1 ]] || fail "dump accepted a missing output argument"
sounio_expect_refusal "$rc" "$WORK/out" "" "missing output path" || fail "missing output argument diagnostic"

expect_refused --ir-roundtrip tests/fixtures/soir/globals_extern_call.sio
expect_refused --ir-dump tests/fixtures/soir/globals_extern_call.sio
expect_ok --ir-roundtrip tests/fixtures/soir/int_calls_roundtrip.sio
expect_ok --ir-dump tests/fixtures/soir/int_calls_roundtrip.sio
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
