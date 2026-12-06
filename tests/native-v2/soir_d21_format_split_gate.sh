#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

COMPILER_CLI="${SOUC_BIN:-$ROOT/bin/madaros}"
RAW_COMPILER="${MADAROS_RAW_BIN:-}"
if [[ -z "$RAW_COMPILER" ]]; then
  if [[ -x "$ROOT/artifacts/self-hosted/madaros" ]]; then
    RAW_COMPILER="$ROOT/artifacts/self-hosted/madaros"
  else
    RAW_COMPILER="$ROOT/bin/madaros-linux-x86_64"
  fi
fi
RUNTIME_TIMEOUT_SECONDS="${SOIR_D21_RUNTIME_TIMEOUT_SECONDS:-30}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/sounio-soir-d21.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

fail() {
  printf 'SOIR_D21_FORMAT_SPLIT_FAIL reason=%s\n' "$1" >&2
  exit 1
}

run_compiler() {
  MADAROS_RAW_BIN="$RAW_COMPILER" "$COMPILER_CLI" "$@"
}

[[ -x "$COMPILER_CLI" ]] || fail compiler_cli_missing
[[ -x "$RAW_COMPILER" ]] || fail raw_compiler_missing
[[ "$(head -c 2 "$RAW_COMPILER" 2>/dev/null)" != '#!' ]] || fail raw_compiler_is_launcher

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT/stdlib}"

for src in \
  self-hosted/ir/serialize.sio \
  self-hosted/ir/soir_v6_writer.sio \
  self-hosted/ir/soir_v6_reader.sio \
  tests/run-pass/madaros_soir_d21_format_split.sio; do
  name="$(basename "$src" .sio)"
  run_compiler check "$src" >"$TMP/$name.check.log" 2>&1 || {
    cat "$TMP/$name.check.log" >&2
    fail "check_$name"
  }
done

SPLIT_ELF="$TMP/madaros_soir_d21_format_split.elf"
run_compiler build tests/run-pass/madaros_soir_d21_format_split.sio -o "$SPLIT_ELF" >"$TMP/split.build.log" 2>&1 || {
  cat "$TMP/split.build.log" >&2
  fail build_split_witness
}
chmod +x "$SPLIT_ELF"
timeout --signal=TERM --kill-after=2s "${RUNTIME_TIMEOUT_SECONDS}s" "$SPLIT_ELF" >"$TMP/split.run.log" 2>&1 || {
  cat "$TMP/split.run.log" >&2
  fail run_split_witness
}
grep -Fxq 'SOIR_D21_FORMAT_SPLIT_PASS' "$TMP/split.run.log" || {
  cat "$TMP/split.run.log" >&2
  fail missing_split_marker
}

compose_and_run_v6() {
  local witness="$1"
  local marker="$2"
  local name composite elf build_log run_log
  name="$(basename "$witness" .sio)"
  composite="$TMP/$name.sio"
  elf="$TMP/$name.elf"
  build_log="$TMP/$name.build.log"
  run_log="$TMP/$name.run.log"
  {
    printf 'module ir::%s_d21_gate\n\n' "$name"
    sed '/^module ir::soir_v6_writer$/d' self-hosted/ir/soir_v6_writer.sio
    sed '/^module ir::soir_v6_reader$/d' self-hosted/ir/soir_v6_reader.sio
    sed -e '/^use ir::soir_v6_writer::\*$/d' \
        -e '/^use ir::soir_v6_reader::\*$/d' \
        "$witness"
  } >"$composite"

  run_compiler check "$composite" >"$build_log" 2>&1 || {
    cat "$build_log" >&2
    fail "check_$name"
  }
  run_compiler --native-v2-compile "$composite" -o "$elf" >>"$build_log" 2>&1 || {
    cat "$build_log" >&2
    fail "build_$name"
  }
  chmod +x "$elf"
  timeout --signal=TERM --kill-after=2s "${RUNTIME_TIMEOUT_SECONDS}s" "$elf" >"$run_log" 2>&1 || {
    cat "$run_log" >&2
    fail "run_$name"
  }
  grep -Fxq "$marker" "$run_log" || {
    cat "$run_log" >&2
    fail "missing_marker_$name"
  }
}

compose_and_run_v6 tests/native-v2/soir_v6_bss_layout_witness.sio SOIR_V6_BSS_LAYOUT_CANONICAL_PASS
compose_and_run_v6 tests/native-v2/soir_v6_bss_layout_reject_witness.sio SOIR_V6_BSS_LAYOUT_REJECT_PASS

echo "SOIR_D21_FORMAT_SPLIT_GATE_OK raw_compiler=$RAW_COMPILER"
