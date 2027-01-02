#!/usr/bin/env bash
# Pillar IX — Tri-Root Cross-ISA Thompson Triangle gate.
# Verifies:
#   1. Sounio pure-decoder SHA-256 auditor matches C++23 oracle byte-for-byte
#      across all 9 real bootstrap listings and the 3 raw ELF binaries.
#   2. Physical/emulated 3x3 cross-assembly round-trip:
#        seed-a (x86-64) + seed-b (x86-64) -> seed-c (AArch64)
#        -> qemu-aarch64 / native aarch64 seed-c (or live GB10 with --live-slurm-spark)
#        -> re-assembles seed-a, seed-b, seed-c bit-identically.
#   3. Fails closed whenever fewer than 9/9 cross-assembly edges execute unless
#      --allow-partial-isa is explicitly passed (which emits PARTIAL_PASS and
#      never claims the 3x3 cross-assembly loop was verified).
set -euo pipefail

LIVE_SPARK=0
ALLOW_PARTIAL_ISA=0
RUN_SELFTEST=0
for arg in "$@"; do
  case "$arg" in
    --live-slurm-spark) LIVE_SPARK=1 ;;
    --allow-partial-isa) ALLOW_PARTIAL_ISA=1 ;;
    --selftest) RUN_SELFTEST=1 ;;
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

elf_emachine() {
  python3 - "$1" <<'PY'
import struct, sys
with open(sys.argv[1], "rb") as f:
    hdr = f.read(20)
if len(hdr) < 20 or hdr[:4] != b"\x7fELF":
    sys.exit(1)
print(struct.unpack("<H", hdr[18:20])[0])
PY
}

if [[ "$RUN_SELFTEST" -eq 1 ]]; then
  SELF_SCRIPT="$ROOT_DIR/scripts/ci/tri_root_cross_isa_trust_gate.sh"
  # 1. Missing ARM64 runner without --allow-partial-isa MUST fail closed.
  if TRI_ROOT_QEMU_AARCH64_BIN=/nonexistent/qemu-aarch64 \
     TRI_ROOT_FORCE_HOST_ARCH=x86_64 \
     bash "$SELF_SCRIPT" >"$TMP_DIR/st1.out" 2>"$TMP_DIR/st1.err"; then
    fail "selftest 1: missing ARM64 runner unexpectedly passed without --allow-partial-isa" # refusal-classifier-exempt: non-compiler bootstrap runner selftest
  fi
  grep -Fq 'TRI_ROOT_EXECUTED_EDGES=6/9' "$TMP_DIR/st1.out" \
    || { cat "$TMP_DIR/st1.out" "$TMP_DIR/st1.err" >&2; fail "selftest 1: missing 6/9 count"; }
  if grep -Fq '3x3 cross-assembly loop verified' "$TMP_DIR/st1.out"; then
    fail "selftest 1: partial run claimed full 3x3 loop"
  fi

  # 2. Missing ARM64 runner WITH --allow-partial-isa emits PARTIAL_PASS, never full PASS.
  TRI_ROOT_QEMU_AARCH64_BIN=/nonexistent/qemu-aarch64 \
  TRI_ROOT_FORCE_HOST_ARCH=x86_64 \
    bash "$SELF_SCRIPT" --allow-partial-isa >"$TMP_DIR/st2.out" 2>"$TMP_DIR/st2.err" \
    || { cat "$TMP_DIR/st2.out" "$TMP_DIR/st2.err" >&2; fail "selftest 2: --allow-partial-isa failed"; }
  grep -Fq 'TRI_ROOT_EXECUTED_EDGES=6/9' "$TMP_DIR/st2.out" \
    || fail "selftest 2: missing 6/9 count"
  grep -Fq 'PARTIAL_PASS [tri-root-cross-isa]: 6/9 edges executed' "$TMP_DIR/st2.out" \
    || fail "selftest 2: missing PARTIAL_PASS marker"
  if grep -Fq '3x3 cross-assembly loop verified' "$TMP_DIR/st2.out"; then
    fail "selftest 2: partial run claimed full 3x3 loop"
  fi

  # 3. Simulated aarch64 host without x86-64 or ARM64 emulation MUST fail closed cleanly
  #    without attempting to execute x86-64 seed-a/seed-b ELF binaries.
  if TRI_ROOT_FORCE_HOST_ARCH=aarch64 \
     TRI_ROOT_QEMU_X86_BIN=/nonexistent/qemu-x86_64 \
     TRI_ROOT_QEMU_AARCH64_BIN=/nonexistent/qemu-aarch64 \
     bash "$SELF_SCRIPT" >"$TMP_DIR/st3.out" 2>"$TMP_DIR/st3.err"; then
    fail "selftest 3: simulated aarch64 without runners unexpectedly passed" # refusal-classifier-exempt: non-compiler bootstrap runner selftest
  fi
  grep -Fq 'TRI_ROOT_EXECUTED_EDGES=0/9' "$TMP_DIR/st3.out" \
    || { cat "$TMP_DIR/st3.out" "$TMP_DIR/st3.err" >&2; fail "selftest 3: expected 0/9 executed edges"; }
  if grep -Eqi 'Exec format error' "$TMP_DIR/st3.err"; then
    fail "selftest 3: attempted to execute incompatible x86-64 seed binary on simulated aarch64"
  fi

  # 4. Post-allocation remote task failure MUST fail closed (NOT node unavailable).
  cat >"$TMP_DIR/mock_srun_task_fail" <<'MOCK'
#!/usr/bin/env bash
echo "TRI_ROOT_REMOTE_TASK_STARTED=1"
echo "seed-c crashed after allocation" >&2
exit 1
MOCK
  chmod +x "$TMP_DIR/mock_srun_task_fail"
  if TRI_ROOT_SRUN_BIN="$TMP_DIR/mock_srun_task_fail" \
     bash "$SELF_SCRIPT" --live-slurm-spark >"$TMP_DIR/st4.out" 2>"$TMP_DIR/st4.err"; then
    fail "selftest 4: post-allocation remote failure was masked as pass"
  fi
  grep -Fq 'live ARM64 execution failed on allocated node' "$TMP_DIR/st4.err" \
    || { cat "$TMP_DIR/st4.out" "$TMP_DIR/st4.err" >&2; fail "selftest 4: wrong diagnostic for post-allocation failure"; }

  # 5. Confirmed Slurm allocation unavailability (no start marker) emits NOT_ESTABLISHED.
  cat >"$TMP_DIR/mock_srun_unavail" <<'MOCK'
#!/usr/bin/env bash
echo "srun: error: Unable to allocate resources: Requested node configuration is not available" >&2
exit 1
MOCK
  chmod +x "$TMP_DIR/mock_srun_unavail"
  TRI_ROOT_SRUN_BIN="$TMP_DIR/mock_srun_unavail" \
    bash "$SELF_SCRIPT" --live-slurm-spark >"$TMP_DIR/st5.out" 2>"$TMP_DIR/st5.err" \
    || { cat "$TMP_DIR/st5.out" "$TMP_DIR/st5.err" >&2; fail "selftest 5: confirmed node unavailability failed"; }
  grep -Fq 'LIVE_ARM64_SILICON=NOT_ESTABLISHED_NODE_UNAVAILABLE' "$TMP_DIR/st5.out" \
    || fail "selftest 5: missing NOT_ESTABLISHED_NODE_UNAVAILABLE marker"

  echo "[tri-root-cross-isa] SELFTEST PASS: 5/5 fail-closed controls verified"
  exit 0
fi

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

echo "TRI_ROOT_LISTING_PARITY=9/9"

# Real 3x3 cross-assembly ceremony with explicit host-ISA runner selection.
A="$ROOT_DIR/bootstrap/roots/a"
B="$ROOT_DIR/bootstrap/roots/b"
C="$ROOT_DIR/bootstrap/roots/c"
cp "$A/seed-a" "$TMP_DIR/seed-a"
cp "$B/seed-b" "$TMP_DIR/seed-b"
chmod +x "$TMP_DIR/seed-a" "$TMP_DIR/seed-b"

HOST_OS="$(uname -s)"
HOST_ARCH="${TRI_ROOT_FORCE_HOST_ARCH:-$(uname -m)}"
QEMU_X86="${TRI_ROOT_QEMU_X86_BIN:-qemu-x86_64}"
QEMU_AARCH64="${TRI_ROOT_QEMU_AARCH64_BIN:-qemu-aarch64}"

X86_RUNNER="none"
if [[ "$HOST_OS" == "Linux" && "$HOST_ARCH" == "x86_64" ]]; then
  X86_RUNNER="native-x86_64"
elif command -v "$QEMU_X86" >/dev/null 2>&1; then
  X86_RUNNER="qemu-x86_64"
fi

AARCH64_RUNNER="none"
if [[ "$HOST_OS" == "Linux" && ( "$HOST_ARCH" == "aarch64" || "$HOST_ARCH" == "arm64" ) ]]; then
  # Only claim native-aarch64 when the host is genuinely ARM64 (not forced in selftest).
  if [[ -z "${TRI_ROOT_FORCE_HOST_ARCH:-}" ]]; then
    AARCH64_RUNNER="native-aarch64"
  elif command -v "$QEMU_AARCH64" >/dev/null 2>&1; then
    AARCH64_RUNNER="qemu-aarch64"
  fi
elif command -v "$QEMU_AARCH64" >/dev/null 2>&1; then
  AARCH64_RUNNER="qemu-aarch64"
fi

run_x86_seed() {
  local bin="$1" in_hex="$2" out_bin="$3"
  if [[ "$X86_RUNNER" == "native-x86_64" ]]; then
    "$bin" < "$in_hex" > "$out_bin"
  else
    "$QEMU_X86" "$bin" < "$in_hex" > "$out_bin"
  fi
}

run_aarch64_seed() {
  local bin="$1" in_bin="$2" out_bin="$3"
  if [[ "$AARCH64_RUNNER" == "native-aarch64" ]]; then
    "$bin" < "$in_bin" > "$out_bin"
  else
    "$QEMU_AARCH64" "$bin" < "$in_bin" > "$out_bin"
  fi
}

EXECUTED_EDGES=0

if [[ "$X86_RUNNER" != "none" ]]; then
  [[ "$(elf_emachine "$TMP_DIR/seed-a")" == "62" ]] || fail "seed-a is not x86-64 (e_machine=62)"
  [[ "$(elf_emachine "$TMP_DIR/seed-b")" == "62" ]] || fail "seed-b is not x86-64 (e_machine=62)"
  run_x86_seed "$TMP_DIR/seed-a" "$A/seed-a.hex" "$TMP_DIR/a_a"
  run_x86_seed "$TMP_DIR/seed-a" "$B/seed-b.hex" "$TMP_DIR/a_b"
  run_x86_seed "$TMP_DIR/seed-a" "$C/seed-c.hex" "$TMP_DIR/a_c"
  run_x86_seed "$TMP_DIR/seed-b" "$A/seed-a.oct" "$TMP_DIR/b_a"
  run_x86_seed "$TMP_DIR/seed-b" "$B/seed-b.oct" "$TMP_DIR/b_b"
  run_x86_seed "$TMP_DIR/seed-b" "$C/seed-c.oct" "$TMP_DIR/b_c"

  for f in a_a b_a; do cmp -s "$TMP_DIR/$f" "$A/seed-a" || fail "$f != seed-a"; done
  for f in a_b b_b; do cmp -s "$TMP_DIR/$f" "$B/seed-b" || fail "$f != seed-b"; done
  for f in a_c b_c; do cmp -s "$TMP_DIR/$f" "$C/seed-c" || fail "$f != seed-c"; done
  [[ "$(elf_emachine "$TMP_DIR/a_c")" == "183" ]] || fail "a_c is not AArch64 (e_machine=183)"
  [[ "$(elf_emachine "$TMP_DIR/b_c")" == "183" ]] || fail "b_c is not AArch64 (e_machine=183)"
  EXECUTED_EDGES=$((EXECUTED_EDGES + 6))
else
  # No x86-64 runner available: do not invoke x86-64 binaries; stage committed seed-c.
  cp "$C/seed-c" "$TMP_DIR/a_c"
  [[ "$(elf_emachine "$TMP_DIR/a_c")" == "183" ]] || fail "committed seed-c is not AArch64 (e_machine=183)"
fi

if [[ "$AARCH64_RUNNER" != "none" ]]; then
  chmod +x "$TMP_DIR/a_c"
  run_aarch64_seed "$TMP_DIR/a_c" "$C/seed-a.bin" "$TMP_DIR/c_a"
  run_aarch64_seed "$TMP_DIR/a_c" "$C/seed-b.bin" "$TMP_DIR/c_b"
  run_aarch64_seed "$TMP_DIR/a_c" "$C/seed-c.bin" "$TMP_DIR/c_c"
  cmp -s "$TMP_DIR/c_a" "$A/seed-a" || fail "$AARCH64_RUNNER c_a != seed-a"
  cmp -s "$TMP_DIR/c_b" "$B/seed-b" || fail "$AARCH64_RUNNER c_b != seed-b"
  cmp -s "$TMP_DIR/c_c" "$C/seed-c" || fail "$AARCH64_RUNNER c_c != seed-c"
  EXECUTED_EDGES=$((EXECUTED_EDGES + 3))
  if [[ "$AARCH64_RUNNER" == "native-aarch64" ]]; then
    echo "TRI_ROOT_NATIVE_AARCH64_LOOP=PASS"
  else
    echo "TRI_ROOT_QEMU_AARCH64_LOOP=PASS"
  fi
else
  echo "TRI_ROOT_AARCH64_LOOP=NOT_ESTABLISHED_NO_RUNNER"
fi

echo "TRI_ROOT_EXECUTED_EDGES=${EXECUTED_EDGES}/9 x86_runner=${X86_RUNNER} aarch64_runner=${AARCH64_RUNNER}"

if [[ "$EXECUTED_EDGES" -ne 9 ]]; then
  if [[ "$ALLOW_PARTIAL_ISA" -eq 1 ]]; then
    echo "PARTIAL_PASS [tri-root-cross-isa]: ${EXECUTED_EDGES}/9 edges executed (--allow-partial-isa; x86_runner=${X86_RUNNER}, aarch64_runner=${AARCH64_RUNNER})"
    exit 0
  fi
  fail "executed ${EXECUTED_EDGES}/9 assembly edges (x86_runner=${X86_RUNNER}, aarch64_runner=${AARCH64_RUNNER}); full 9/9 cross-ISA execution required unless --allow-partial-isa is explicitly passed"
fi

if [[ "$LIVE_SPARK" -eq 1 ]]; then
  SRUN_BIN="${TRI_ROOT_SRUN_BIN:-/home/devsounio/bin/srun}"
  if [[ -x "$SRUN_BIN" ]]; then
    SC_B64="$(base64 -w0 "$TMP_DIR/a_c")"
    LA_B64="$(base64 -w0 "$C/seed-a.bin")"
    LB_B64="$(base64 -w0 "$C/seed-b.bin")"
    LC_B64="$(base64 -w0 "$C/seed-c.bin")"
    set +e
    GOMAXPROCS=1 "$SRUN_BIN" --immediate=10 -p gpu-orangefs -w gpuorangefs-multi-spark-3c59 --quiet \
      bash -c "set -euo pipefail; echo TRI_ROOT_REMOTE_TASK_STARTED=1; D=\$(mktemp -d /tmp/triroot-a64.XXXXXX); trap 'rm -rf \"\$D\"' EXIT; printf '%s' '$SC_B64' | base64 -d >\"\$D/seed-c\"; chmod +x \"\$D/seed-c\"; printf '%s' '$LA_B64' | base64 -d | \"\$D/seed-c\" >\"\$D/a\"; printf '%s' '$LB_B64' | base64 -d | \"\$D/seed-c\" >\"\$D/b\"; printf '%s' '$LC_B64' | base64 -d | \"\$D/seed-c\" >\"\$D/c\"; uname -m; sha256sum \"\$D/a\" \"\$D/b\" \"\$D/c\" | awk '{print \$1}'" \
      >"$TMP_DIR/spark.out" 2>"$TMP_DIR/spark.err"
    src=$?
    set -e
    if grep -q '^TRI_ROOT_REMOTE_TASK_STARTED=1$' "$TMP_DIR/spark.out"; then
      if [[ "$src" -ne 0 ]]; then
        fail "live ARM64 execution failed on allocated node (rc=${src}): $(tr '\n' ' ' < "$TMP_DIR/spark.err") $(tr '\n' ' ' < "$TMP_DIR/spark.out")"
      fi
      WANT_A="$(sha256sum "$A/seed-a" | awk '{print $1}')"
      WANT_B="$(sha256sum "$B/seed-b" | awk '{print $1}')"
      WANT_C="$(sha256sum "$C/seed-c" | awk '{print $1}')"
      GOT_ARCH="$(sed -n '2p' "$TMP_DIR/spark.out")"
      GOT_A="$(sed -n '3p' "$TMP_DIR/spark.out")"
      GOT_B="$(sed -n '4p' "$TMP_DIR/spark.out")"
      GOT_C="$(sed -n '5p' "$TMP_DIR/spark.out")"
      [[ "$GOT_ARCH" == "aarch64" && "$GOT_A" == "$WANT_A" && "$GOT_B" == "$WANT_B" && "$GOT_C" == "$WANT_C" ]] \
        || { cat "$TMP_DIR/spark.out" >&2; fail "live ARM64 execution failed on allocated node: SHA-256 mismatch"; }
      echo "LIVE_ARM64_SILICON=PASS node=gpuorangefs-multi-spark-3c59 arch=$GOT_ARCH"
    elif grep -Eq 'Unable to allocate resources|Required node not available|Partition .* not available|Node .* not available|Socket timed out|slurm_receive_msg|Immediate execution impossible|Invalid partition|srun: error:.*allocate' "$TMP_DIR/spark.err"; then
      echo "LIVE_ARM64_SILICON=NOT_ESTABLISHED_NODE_UNAVAILABLE"
    else
      fail "srun failed before remote start with unexpected error (rc=${src}): $(tr '\n' ' ' < "$TMP_DIR/spark.err")"
    fi
  else
    echo "LIVE_ARM64_SILICON=NOT_ESTABLISHED_NO_SRUN"
  fi
fi

echo "[tri-root-cross-isa] PASS: 9/9 listings, Sounio==C++23 SHA-256, 3x3 cross-assembly loop verified (9/9 edges executed)"
