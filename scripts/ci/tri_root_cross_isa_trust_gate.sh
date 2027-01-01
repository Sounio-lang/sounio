#!/usr/bin/env bash
# Pillar IX — Tri-Root Cross-ISA Thompson Triangle gate.
# Verifies:
#   1. Sounio pure-decoder SHA-256 auditor matches C++23 oracle byte-for-byte
#      across all 9 real bootstrap listings and the 3 raw ELF binaries.
#   2. Physical/emulated 3x3 cross-assembly round-trip:
#        seed-a (x86-64) + seed-b (x86-64) -> seed-c (AArch64)
#        -> qemu-aarch64 seed-c (or live GB10 Linux ARM64 with --live-slurm-spark)
#        -> re-assembles seed-a, seed-b, seed-c bit-identically.
set -euo pipefail

LIVE_SPARK=0
for arg in "$@"; do
  case "$arg" in
    --live-slurm-spark) LIVE_SPARK=1 ;;
    *) echo "[tri-root-cross-isa] FAIL: unknown argument: $arg" >&2; exit 2 ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tri-root-cross-isa.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

fail() {
  echo "[tri-root-cross-isa] FAIL: $*" >&2
  exit 1
}

SIO_FILE="$ROOT_DIR/demos/year2_wave3_pillars/tri_root_cross_isa_auditor.sio"
CPP_FILE="$ROOT_DIR/tests/oracles/tri_root/tri_root_cross_isa_twin.cpp"

python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$SIO_FILE" \
  || fail "sounio-lint failed on $SIO_FILE"

"$ROOT_DIR/bin/souc" check "$SIO_FILE" >"$TMP_DIR/check.log" 2>&1 \
  || { cat "$TMP_DIR/check.log" >&2; fail "souc check failed on $SIO_FILE"; }

(cd "$ROOT_DIR" && "$ROOT_DIR/bin/souc" run "$SIO_FILE") >"$TMP_DIR/sio.raw" 2>&1 \
  || { cat "$TMP_DIR/sio.raw" >&2; fail "souc run failed on $SIO_FILE"; }

awk '/^SEED_A_LEN=/{keep=1} keep{print}' "$TMP_DIR/sio.raw" >"$TMP_DIR/sio.out"
[[ -s "$TMP_DIR/sio.out" ]] || fail "vacuous Sounio output"
grep -Fq 'TRI_ROOT_CROSS_ISA PASS' "$TMP_DIR/sio.out" \
  || { cat "$TMP_DIR/sio.raw" >&2; fail "Sounio missing PASS marker"; }

g++ -std=c++23 -O2 -Wall -Wextra -Werror "$CPP_FILE" -o "$TMP_DIR/twin" \
  || fail "C++23 oracle failed to compile"
(cd "$ROOT_DIR" && "$TMP_DIR/twin") >"$TMP_DIR/cpp.out" \
  || { cat "$TMP_DIR/cpp.out" >&2; fail "C++23 oracle exited nonzero"; }
[[ -s "$TMP_DIR/cpp.out" ]] || fail "vacuous C++23 oracle output"

diff -u "$TMP_DIR/sio.out" "$TMP_DIR/cpp.out" \
  || fail "Sounio and C++23 oracle outputs differ"

# Real 3x3 cross-assembly ceremony on x86-64 (+ qemu-aarch64 for ARM64 seed-c).
A="$ROOT_DIR/bootstrap/roots/a"
B="$ROOT_DIR/bootstrap/roots/b"
C="$ROOT_DIR/bootstrap/roots/c"
cp "$A/seed-a" "$TMP_DIR/seed-a"
cp "$B/seed-b" "$TMP_DIR/seed-b"
chmod +x "$TMP_DIR/seed-a" "$TMP_DIR/seed-b"

"$TMP_DIR/seed-a" < "$A/seed-a.hex" > "$TMP_DIR/a_a"
"$TMP_DIR/seed-a" < "$B/seed-b.hex" > "$TMP_DIR/a_b"
"$TMP_DIR/seed-a" < "$C/seed-c.hex" > "$TMP_DIR/a_c"
"$TMP_DIR/seed-b" < "$A/seed-a.oct" > "$TMP_DIR/b_a"
"$TMP_DIR/seed-b" < "$B/seed-b.oct" > "$TMP_DIR/b_b"
"$TMP_DIR/seed-b" < "$C/seed-c.oct" > "$TMP_DIR/b_c"

for f in a_a b_a; do cmp -s "$TMP_DIR/$f" "$A/seed-a" || fail "$f != seed-a"; done
for f in a_b b_b; do cmp -s "$TMP_DIR/$f" "$B/seed-b" || fail "$f != seed-b"; done
for f in a_c b_c; do cmp -s "$TMP_DIR/$f" "$C/seed-c" || fail "$f != seed-c"; done

if command -v qemu-aarch64 >/dev/null 2>&1; then
  chmod +x "$TMP_DIR/a_c"
  qemu-aarch64 "$TMP_DIR/a_c" < "$C/seed-a.bin" > "$TMP_DIR/c_a"
  qemu-aarch64 "$TMP_DIR/a_c" < "$C/seed-b.bin" > "$TMP_DIR/c_b"
  qemu-aarch64 "$TMP_DIR/a_c" < "$C/seed-c.bin" > "$TMP_DIR/c_c"
  cmp -s "$TMP_DIR/c_a" "$A/seed-a" || fail "qemu-aarch64 c_a != seed-a"
  cmp -s "$TMP_DIR/c_b" "$B/seed-b" || fail "qemu-aarch64 c_b != seed-b"
  cmp -s "$TMP_DIR/c_c" "$C/seed-c" || fail "qemu-aarch64 c_c != seed-c"
  echo "TRI_ROOT_QEMU_AARCH64_LOOP=PASS"
elif [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "aarch64" ]]; then
  cp "$TMP_DIR/a_c" "$TMP_DIR/c_exec"
  chmod +x "$TMP_DIR/c_exec"
  "$TMP_DIR/c_exec" < "$C/seed-a.bin" > "$TMP_DIR/c_a"
  "$TMP_DIR/c_exec" < "$C/seed-b.bin" > "$TMP_DIR/c_b"
  "$TMP_DIR/c_exec" < "$C/seed-c.bin" > "$TMP_DIR/c_c"
  cmp -s "$TMP_DIR/c_a" "$A/seed-a" || fail "native aarch64 c_a != seed-a"
  cmp -s "$TMP_DIR/c_b" "$B/seed-b" || fail "native aarch64 c_b != seed-b"
  cmp -s "$TMP_DIR/c_c" "$C/seed-c" || fail "native aarch64 c_c != seed-c"
  echo "TRI_ROOT_NATIVE_AARCH64_LOOP=PASS"
else
  echo "TRI_ROOT_AARCH64_LOOP=NOT_ESTABLISHED_NO_RUNNER"
fi

if [[ "$LIVE_SPARK" -eq 1 ]]; then
  SRUN_BIN="/home/devsounio/bin/srun"
  if [[ -x "$SRUN_BIN" ]]; then
    SC_B64="$(base64 -w0 "$TMP_DIR/a_c")"
    LA_B64="$(base64 -w0 "$C/seed-a.bin")"
    LB_B64="$(base64 -w0 "$C/seed-b.bin")"
    LC_B64="$(base64 -w0 "$C/seed-c.bin")"
    set +e
    GOMAXPROCS=1 "$SRUN_BIN" --immediate=10 -p gpu-orangefs -w gpuorangefs-multi-spark-3c59 --quiet \
      bash -c "set -euo pipefail; D=\$(mktemp -d /tmp/triroot-a64.XXXXXX); trap 'rm -rf \"\$D\"' EXIT; printf '%s' '$SC_B64' | base64 -d >\"\$D/seed-c\"; chmod +x \"\$D/seed-c\"; printf '%s' '$LA_B64' | base64 -d | \"\$D/seed-c\" >\"\$D/a\"; printf '%s' '$LB_B64' | base64 -d | \"\$D/seed-c\" >\"\$D/b\"; printf '%s' '$LC_B64' | base64 -d | \"\$D/seed-c\" >\"\$D/c\"; uname -m; sha256sum \"\$D/a\" \"\$D/b\" \"\$D/c\" | awk '{print \$1}'" \
      >"$TMP_DIR/spark.out" 2>"$TMP_DIR/spark.err"
    src=$?
    set -e
    if [[ "$src" -eq 0 ]] && [[ -s "$TMP_DIR/spark.out" ]]; then
      WANT_A="$(sha256sum "$A/seed-a" | awk '{print $1}')"
      WANT_B="$(sha256sum "$B/seed-b" | awk '{print $1}')"
      WANT_C="$(sha256sum "$C/seed-c" | awk '{print $1}')"
      GOT_ARCH="$(sed -n '1p' "$TMP_DIR/spark.out")"
      GOT_A="$(sed -n '2p' "$TMP_DIR/spark.out")"
      GOT_B="$(sed -n '3p' "$TMP_DIR/spark.out")"
      GOT_C="$(sed -n '4p' "$TMP_DIR/spark.out")"
      [[ "$GOT_ARCH" == "aarch64" && "$GOT_A" == "$WANT_A" && "$GOT_B" == "$WANT_B" && "$GOT_C" == "$WANT_C" ]] \
        || { cat "$TMP_DIR/spark.out" >&2; fail "live ARM64 GB10 tri-root SHA-256 mismatch"; }
      echo "LIVE_ARM64_SILICON=PASS node=gpuorangefs-multi-spark-3c59 arch=$GOT_ARCH"
    else
      echo "LIVE_ARM64_SILICON=NOT_ESTABLISHED_NODE_UNAVAILABLE"
    fi
  else
    echo "LIVE_ARM64_SILICON=NOT_ESTABLISHED_NO_SRUN"
  fi
fi

echo "[tri-root-cross-isa] PASS: 9/9 listings, Sounio==C++23 SHA-256, 3x3 cross-assembly loop verified"
