#!/usr/bin/env bash
# ADR-023 §1 bounds check. Local, by-value parameter and struct-field array
# indexing compares the index (unsigned) with the logical length in the object
# header and exits 101 when it is out of range. It is on by default;
# SOUNIO_NV2_BOUNDS_CHECK=0 at compile time turns it off.
#
# Checks, with the compiler under test (probe=1 / probe=0 set the variable,
# "default" builds with it unset):
#   - with the variable unset, an out-of-range local index exits 101 (the
#     default is on);
#   - each out-of-range fixture exits 101 with the probe on and never prints
#     NOT_REACHED;
#   - the in-range control prints BOUNDS_IN_RANGE_OK with the probe on and off;
#   - the out-of-range fixtures do not exit 101 with the probe off (the probe,
#     not something else, is what stops them).
#
# Usage: madaros_bounds_check_probe_gate.sh   (MADAROS_BIN = compiler under
#                                              test, default bin/souc)
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MADAROS="${MADAROS_BIN:-$ROOT_DIR/bin/souc}"
DIR="$ROOT_DIR/tests/madaros-bounds"
WORK="$(mktemp -d /tmp/sounio-bounds-probe.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
fail() { echo "[madaros-bounds-probe] FAIL: $*" >&2; exit 1; }

build() { # build <src> <out> <flag>
  ( ulimit -s 1572864 2>/dev/null || true
    SOUNIO_NV2_BOUNDS_CHECK="$3" "$MADAROS" build "$1" "$2" ) >"$WORK/build.log" 2>&1 \
    || { tail -n 20 "$WORK/build.log" >&2; fail "build failed: $1 (probe=$3)"; }
  chmod +x "$2"
}
build_default() { # build_default <src> <out>: SOUNIO_NV2_BOUNDS_CHECK unset
  ( ulimit -s 1572864 2>/dev/null || true
    env -u SOUNIO_NV2_BOUNDS_CHECK "$MADAROS" build "$1" "$2" ) >"$WORK/build.log" 2>&1 \
    || { tail -n 20 "$WORK/build.log" >&2; fail "build failed: $1 (default)"; }
  chmod +x "$2"
}
run() { # run <elf> -> sets RC and OUT
  set +e; OUT="$("$1" 2>&1)"; RC=$?; set -e
}

build_default "$DIR/local_oob.sio" "$WORK/local_oob.default"
run "$WORK/local_oob.default"
[[ "$RC" -eq 101 ]] || fail "local_oob built with the variable unset: rc=$RC (want 101; the check is on by default)"
[[ "$OUT" != *NOT_REACHED* ]] || fail "local_oob (default) ran past the out-of-range index"

for name in local_oob param_negative struct_field_store; do
  build "$DIR/$name.sio" "$WORK/$name.on" 1
  run "$WORK/$name.on"
  [[ "$RC" -eq 101 ]] || fail "$name with the probe on: rc=$RC (want 101)"
  [[ "$OUT" != *NOT_REACHED* ]] || fail "$name ran past the out-of-range index"
  build "$DIR/$name.sio" "$WORK/$name.off" 0
  run "$WORK/$name.off"
  [[ "$RC" -ne 101 ]] || fail "$name exits 101 with the probe off; the probe is not what stops it"
done

for flag in 1 0; do
  build "$DIR/in_bounds.sio" "$WORK/in_bounds.$flag" "$flag"
  run "$WORK/in_bounds.$flag"
  [[ "$RC" -eq 0 && "$OUT" == "BOUNDS_IN_RANGE_OK" ]] || fail "in_bounds (probe=$flag): rc=$RC output=$(tr '\n' ' ' <<<"$OUT")"
done

# Global arrays reached through a reference have no object header: the probe
# must skip them, not read the previous global (false 101) or the gap below
# BSS (SIGSEGV).
for pair in global_first_by_ref:GLOBAL_FIRST_BY_REF_OK global_by_ref:GLOBAL_BY_REF_OK; do
  name="${pair%%:*}"; want="${pair#*:}"
  for flag in 1 0; do
    build "$DIR/$name.sio" "$WORK/$name.$flag" "$flag"
    run "$WORK/$name.$flag"
    [[ "$RC" -eq 0 && "$OUT" == "$want" ]] || fail "$name (probe=$flag): rc=$RC output=$(tr '\n' ' ' <<<"$OUT")"
  done
done
# CpuBuf accessors (stdlib/tensor2/cpu_kernel) check their index themselves: the
# out-of-range ck_get exits 101 whatever the compiler probe is set to.
for flag in 1 0; do
  build "$DIR/cpubuf_get_oob.sio" "$WORK/cpubuf_get_oob.$flag" "$flag"
  run "$WORK/cpubuf_get_oob.$flag"
  [[ "$RC" -eq 101 ]] || fail "cpubuf_get_oob (probe=$flag): rc=$RC (want 101)"
  [[ "$OUT" == 7* ]] || fail "cpubuf_get_oob (probe=$flag): in-range read did not print 7: $(tr "\n" " " <<<"$OUT")"
  [[ "$OUT" != *NOT_REACHED* ]] || fail "cpubuf_get_oob (probe=$flag) ran past the out-of-range ck_get"

  # The size guard is also independent of the compiler probe. Capture bytes in
  # a file so even a stray newline counts as output.
  size_test="$WORK/cpubuf_alloc_overflow.$flag"
  build "$DIR/cpubuf_alloc_overflow.sio" "$size_test" "$flag"
  "$size_test" boundary || fail "CpuBuf length boundary or small buffer failed (probe=$flag)"
  for mode in "" adopt master; do
    rc=0
    "$size_test" ${mode:+"$mode"} >"$WORK/size.out" 2>&1 || rc=$?
    [[ "$rc" -eq 101 && ! -s "$WORK/size.out" ]] || fail "CpuBuf ${mode:-alloc} (probe=$flag): expected silent exit 101, got rc=$rc, $(wc -c < "$WORK/size.out") bytes"
  done
done
echo "[madaros-bounds-probe] PASS: the check is on by default; out-of-range local, parameter and struct-field indices exit 101; in-range code, including global arrays by reference, is unchanged; CpuBuf rejects invalid indices and oversized lengths with the probe on or off"
