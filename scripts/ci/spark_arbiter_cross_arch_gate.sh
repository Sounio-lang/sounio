#!/usr/bin/env bash
# Pillar VIII — Spark Pair Arbiter mutual exclusion & cross-architecture
# x86-64 <-> ARM64 GB10 Spark Kulisch136 + TMR syndrome fusion gate.
#
# Offline mode (default, safe for GitHub Actions):
#   - runs spark_pair_arbiter_policy.sio (30 vectors including live 2026-12-31
#     spark-3c59=mix / spark-8e54=drain asymmetric refusal, same-epoch recovery
#     refusal, SLURM_OWNED authority revalidation, and unknown-state refusal)
#   - compiles cross_arch_kulisch136_shard.sio to BOTH x86_64-linux (EM_X86_64=62)
#     and aarch64-linux (EM_AARCH64=183) static ELF64 binaries and verifies e_machine
#   - executes x86-64 binary and fuses shard0 x86-64 (+) shard1 x86-64 via C++23 oracle
#     (explicitly reporting ARM64 execution as NOT ESTABLISHED in offline mode)
#
# Live mode (--live-slurm-spark):
#   - ships the cross-compiled static ARM64 ELF64 to physical Grace-Blackwell GB10
#     Slurm node `gpuorangefs-multi-spark-3c59` via /home/devsounio/bin/srun
#   - executes Shard 1 live on ARM64 hardware, cleans up remote /tmp file
#   - diffs full limb-by-limb + TMR syndrome outputs byte-for-byte (x86-64 == aarch64)
#   - fuses Shard 0 (x86-64) (+) Shard 1 (aarch64 GB10) via C++23 oracle (0 ULP diff)
set -euo pipefail

LIVE_SPARK=0
for arg in "$@"; do
  case "$arg" in
    --live-slurm-spark) LIVE_SPARK=1 ;;
    *) echo "[spark-cross-arch] FAIL: unknown argument: $arg" >&2; exit 2 ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/spark-cross-arch.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

fail() {
  echo "[spark-cross-arch] FAIL: $*" >&2
  exit 1
}

POLICY_SIO="$ROOT_DIR/demos/year2_wave2_pillars/spark_pair_arbiter_policy.sio"
SHARD_SIO="$ROOT_DIR/demos/year2_wave2_pillars/cross_arch_kulisch136_shard.sio"
CPP_FILE="$ROOT_DIR/tests/oracles/spark_cross_arch/spark_arbiter_cross_arch_twin.cpp"

python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$POLICY_SIO" \
  || fail "sounio-lint failed on $POLICY_SIO"
python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$SHARD_SIO" \
  || fail "sounio-lint failed on $SHARD_SIO"

"$ROOT_DIR/bin/souc" run "$POLICY_SIO" >"$TMP_DIR/policy.raw" 2>&1 \
  || { cat "$TMP_DIR/policy.raw" >&2; fail "spark_pair_arbiter_policy.sio failed"; }
grep -Fq 'ARBITER_PASSED=30' "$TMP_DIR/policy.raw" \
  || { cat "$TMP_DIR/policy.raw" >&2; fail "policy did not pass all 30 vectors"; }
grep -Fq 'SPARK_PAIR_ARBITER PASS' "$TMP_DIR/policy.raw" \
  || { cat "$TMP_DIR/policy.raw" >&2; fail "policy missing PASS marker"; }

# Build BOTH architectures explicitly via Madaros.
"$ROOT_DIR/bin/madaros" build "$SHARD_SIO" -t x86_64-linux -o "$TMP_DIR/shard_x86.elf" >"$TMP_DIR/bx86.log" 2>&1 \
  || { cat "$TMP_DIR/bx86.log" >&2; fail "x86_64-linux build failed"; }
"$ROOT_DIR/bin/madaros" build "$SHARD_SIO" -t aarch64-linux -o "$TMP_DIR/shard_a64.elf" >"$TMP_DIR/ba64.log" 2>&1 \
  || { cat "$TMP_DIR/ba64.log" >&2; fail "aarch64-linux build failed"; }

python3 - "$TMP_DIR/shard_x86.elf" "$TMP_DIR/shard_a64.elf" <<'PY'
import struct, sys
for path, want in [(sys.argv[1], 62), (sys.argv[2], 183)]:
    data = open(path, "rb").read(20)
    if data[:4] != b"\x7fELF":
        raise SystemExit(f"{path}: not ELF")
    e_machine = struct.unpack_from("<H", data, 18)[0]
    if e_machine != want:
        raise SystemExit(f"{path}: e_machine={e_machine}, expected {want}")
    print(f"ELF_VERIFIED path={path} e_machine={e_machine}")
PY

"$TMP_DIR/shard_x86.elf" >"$TMP_DIR/x86.out" 2>&1 \
  || { cat "$TMP_DIR/x86.out" >&2; fail "x86_64 binary execution failed"; }
[[ -s "$TMP_DIR/x86.out" ]] || fail "vacuous x86_64 output"
grep -Fq 'CROSS_ARCH_KULISCH136 PASS' "$TMP_DIR/x86.out" \
  || { cat "$TMP_DIR/x86.out" >&2; fail "x86_64 binary missing PASS marker"; }

g++ -std=c++23 -O2 -Wall -Wextra -Werror "$CPP_FILE" -o "$TMP_DIR/oracle" \
  || fail "C++23 cross-arch oracle failed to compile"

if [[ "$LIVE_SPARK" -eq 1 ]]; then
  SRUN_BIN="/home/devsounio/bin/srun"
  [[ -x "$SRUN_BIN" ]] || fail "srun not found at $SRUN_BIN"
  B64_PATH="$TMP_DIR/shard_a64.b64"
  base64 -w0 "$TMP_DIR/shard_a64.elf" >"$B64_PATH"
  attempt=1
  ok=0
  while [[ "$attempt" -le 5 ]]; do
    set +e
    GOMAXPROCS=1 "$SRUN_BIN" -p gpu-orangefs -w gpuorangefs-multi-spark-3c59 --quiet \
      bash -c 'set -euo pipefail; T=$(mktemp /tmp/sounio-a64.XXXXXX.elf); trap "rm -f \"$T\"" EXIT; base64 -d >"$T"; chmod +x "$T"; uname -m; "$T"' \
      <"$B64_PATH" >"$TMP_DIR/a64.raw" 2>"$TMP_DIR/a64.err"
    rc=$?
    set -e
    if [[ "$rc" -eq 0 ]] && grep -Fq 'CROSS_ARCH_KULISCH136 PASS' "$TMP_DIR/a64.raw"; then
      ok=1
      break
    fi
    sleep 2
    attempt=$((attempt + 1))
  done
  [[ "$ok" -eq 1 ]] || { cat "$TMP_DIR/a64.err" "$TMP_DIR/a64.raw" >&2; fail "live ARM64 GB10 Slurm run failed after 5 attempts"; }
  head -n1 "$TMP_DIR/a64.raw" | grep -qx 'aarch64' \
    || { cat "$TMP_DIR/a64.raw" >&2; fail "remote node did not report aarch64"; }
  tail -n +2 "$TMP_DIR/a64.raw" >"$TMP_DIR/a64.out"
  diff -u "$TMP_DIR/x86.out" "$TMP_DIR/a64.out" \
    || fail "x86-64 and live ARM64 GB10 outputs diverged"
  "$TMP_DIR/oracle" "$TMP_DIR/x86.out" "$TMP_DIR/a64.out" >"$TMP_DIR/oracle.out" \
    || { cat "$TMP_DIR/oracle.out" >&2; fail "C++23 cross-arch fusion oracle failed"; }
  grep -Fq 'CROSS_ARCH_ORACLE PASS' "$TMP_DIR/oracle.out" \
    || { cat "$TMP_DIR/oracle.out" >&2; fail "oracle missing PASS marker"; }
  cat "$TMP_DIR/oracle.out"
  echo "[spark-cross-arch] PASS (LIVE ARM64 GB10 gpuorangefs-multi-spark-3c59): 24 policy vectors, EM_X86_64=62 & EM_AARCH64=183, 0-ULP x86-64(+)aarch64 Kulisch136 fusion OK"
else
  "$TMP_DIR/oracle" "$TMP_DIR/x86.out" "$TMP_DIR/x86.out" >"$TMP_DIR/oracle.out" \
    || { cat "$TMP_DIR/oracle.out" >&2; fail "C++23 offline fusion oracle failed"; }
  grep -Fq 'CROSS_ARCH_ORACLE PASS' "$TMP_DIR/oracle.out" \
    || { cat "$TMP_DIR/oracle.out" >&2; fail "oracle missing PASS marker"; }
  cat "$TMP_DIR/oracle.out"
  echo "[spark-cross-arch] PASS (offline build-verify; ARM64 execution NOT ESTABLISHED without --live-slurm-spark): 30 policy vectors, EM_X86_64=62 & EM_AARCH64=183 OK"
fi
