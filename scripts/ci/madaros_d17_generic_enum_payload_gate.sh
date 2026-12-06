#!/usr/bin/env bash
# Focused CI gate for ADR-028 D-17 / KL-20 minimal generic enum payload slice in Madaros.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/lib/classify_compile.sh"

MADAROS="${MADAROS_BIN:-${SOUC_BIN:-$ROOT_DIR/bin/madaros}}"
CALLER_DIR="${SOUNIO_MADAROS_D17_GATE_DIR:-}"
if [[ -n "$CALLER_DIR" ]]; then
  mkdir -p "$CALLER_DIR"
  WORK="$(mktemp -d "$CALLER_DIR/run.XXXXXX")"
else
  WORK="$(mktemp -d "${TMPDIR:-/tmp}/sounio-madaros-d17.XXXXXX")"
fi
KEEP_WORK="${SOUNIO_MADAROS_D17_GATE_KEEP:-0}"
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"

cleanup_work() {
  if [[ "$KEEP_WORK" != "1" && -n "${WORK:-}" && -d "$WORK" ]]; then
    rm -rf "$WORK"
  fi
}
trap cleanup_work EXIT

fail() { echo "[madaros-d17] FAIL: $*" >&2; exit 1; }
pass() { echo "[madaros-d17] PASS: $*"; }

build_and_run_check_stdout() {
  local name="$1" src="$2" check_stdout="$3" expected_out="${4:-}"
  local elf="$WORK/$name.elf" log="$WORK/$name.build.log"
  rm -f "$elf"
  set +e
  "$MADAROS" build "$src" -o "$elf" >"$log" 2>&1
  local brc=$?
  set -e
  if [[ "$brc" -ne 0 || ! -s "$elf" ]]; then
    tail -n 30 "$log" >&2 || true
    fail "$name: build failed (rc=$brc)"
  fi
  chmod +x "$elf"
  set +e
  local out
  out="$("$elf" 2>&1)"
  local rrc=$?
  set -e
  if [[ "$rrc" -ne 0 ]]; then
    fail "$name: execution failed (rc=$rrc, out=$out)"
  fi
  if [[ "$check_stdout" == "1" && "$out" != "$expected_out" ]]; then
    fail "$name: expected stdout [$expected_out], got [$out]"
  fi
  pass "$name (rc=0)"
}

check_compile_fail_fixture() {
  local src="$1"
  local name
  name="$(basename "$src" .sio)"
  local pattern
  pattern="$(sed -n 's/^\/\/@ error-pattern:[[:space:]]*//p' "$src" | head -n 1)"
  if [[ -z "$pattern" ]]; then
    fail "$name: missing //@ error-pattern header"
  fi
  local log="$WORK/$name.check.log"
  set +e
  "$MADAROS" check "$src" >"$log" 2>&1
  local crc=$?
  set -e
  if [[ "$crc" -eq 0 ]]; then
    fail "$name: unexpectedly succeeded typecheck"
  fi
  if ! sounio_expect_refusal "$crc" "$log" "" "$pattern"; then
    cat "$log" >&2 || true
    fail "$name: expected classified refusal [$pattern] (rc=$crc)"
  fi
  pass "compile-fail $name ($pattern)"
}

echo "[madaros-d17] madaros=$MADAROS"

cat > "$WORK/generic_payload_baseline.sio" <<'EOF'
enum E<T> { Empty, Value(T) }

fn read(value: E<i64>) -> i64 {
    match value {
        E::Empty => 0,
        E::Value(x) => x,
    }
}

fn main() with IO {
    let value: E<i64> = E::Value(42)
    print_int(read(value))
    print("\n")
}
EOF

cat > "$WORK/monomorphic_payload_control.sio" <<'EOF'
enum E { Empty, Value(i64) }

fn read(value: E) -> i64 {
    match value {
        E::Empty => 0,
        E::Value(x) => x,
    }
}

fn main() with IO {
    let value: E = E::Value(42)
    print_int(read(value))
    print("\n")
}
EOF

EXPECTED_BASIC_OUT=$'val=42\nunit=0\ntf_val=42\ntf_unit=7\nret_val=42\ncall_unit=7'

build_and_run_check_stdout "generic_payload_baseline" "$WORK/generic_payload_baseline.sio" 1 "42"
build_and_run_check_stdout "monomorphic_payload_control" "$WORK/monomorphic_payload_control.sio" 1 "42"
build_and_run_check_stdout "enum_generic_payload_basic" "$ROOT_DIR/tests/run-pass/enum_generic_payload_basic.sio" 1 "$EXPECTED_BASIC_OUT"

for f in "$ROOT_DIR/tests/compile-fail/enum_generic_payload_"*.sio; do
  check_compile_fail_fixture "$f"
done

for f in "$ROOT_DIR/tests/run-pass/enum_payload_"*.sio; do
  build_and_run_check_stdout "$(basename "$f" .sio)" "$f" 0 ""
done

for f in "$ROOT_DIR/tests/compile-fail/enum_payload_"*.sio; do
  check_compile_fail_fixture "$f"
done
