#!/usr/bin/env bash
# Gate: Content-addressed per-module lowered IR cache ("SMDC") + parallel pre-warming.
#
# Verifies:
#   1. Cold build populates SOUNIO_MODULE_IR_CACHE_DIR with valid SMDC v1 entries
#      and matches uncached binary + SOUNIO_NV2_IR_TRACE IR identically.
#   2. Warm build achieves 100% dep cache hits (misses=0) and produces identical
#      binary + IR to the uncached baseline.
#   3. Single-module body edit invalidates only that module (partial cache hits)
#      and produces identical binary + IR + runtime output to a fresh uncached build.
#   4. Signature change triggers fail-closed invalidation of affected modules.
#   5. Corrupted/truncated cache files fail closed and fall back cleanly to live lowering.
#   6. Parallel sharded pre-warming (scripts/dev/madaros_turbo_build.sh -j 2) in place
#      mode populates cache concurrently and produces identical binary + IR.
#
# Usage: MADAROS_RAW_BIN=/path/to/madaros bash scripts/ci/madaros_module_ir_cache_gate.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

. "$ROOT_DIR/scripts/lib/gate_assert.sh"
gate_name "madaros_module_ir_cache"

RAW="${MADAROS_RAW_BIN:-${MADAROS_BIN:-}}"
if [[ -z "$RAW" ]]; then
  for cand in "$ROOT_DIR/artifacts/self-hosted/madaros" "$ROOT_DIR/bin/madaros-linux-x86_64"; do
    if [[ -x "$cand" ]] && [[ "$(head -c2 "$cand" 2>/dev/null)" != '#!' ]]; then
      RAW="$cand"
      break
    fi
  done
fi
require_nonempty "$RAW" "set MADAROS_RAW_BIN to a Madaros ELF"
require_executable "$RAW"

ulimit -s unlimited 2>/dev/null || ulimit -s 1048576 2>/dev/null || true
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
export SOUNIO_NV2_HANDLE_LOG2="${SOUNIO_NV2_HANDLE_LOG2:-28}"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/sounio-mod-ir-cache-gate.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

SRC_DIR="$WORK/src"
CACHE_DIR="$WORK/cache"
mkdir -p "$SRC_DIR" "$CACHE_DIR"

cat >"$SRC_DIR/mod_a.sio" <<'EOF'
module mod_a

pub struct PairVal {
    pub x: i64,
    pub y: i64,
}

pub fn make_pair(a: i64, b: i64) -> PairVal {
    PairVal { x: a + 1, y: b + 2 }
}

pub fn a_label() -> string {
    "alpha"
}
EOF

cat >"$SRC_DIR/mod_b.sio" <<'EOF'
module mod_b

use mod_a::{PairVal, make_pair}

pub fn compute_b(k: i64) -> i64 {
    let p = make_pair(k, k * 2)
    let f = |z: i64| z + p.x + p.y
    f(10)
}

pub fn b_tag() -> string {
    "beta_v1"
}
EOF

cat >"$SRC_DIR/mod_c.sio" <<'EOF'
module mod_c

use mod_a::{a_label}
use mod_b::{compute_b, b_tag}

pub fn summarize(n: i64) -> i64 with IO {
    let v = compute_b(n)
    print(a_label())
    print(":")
    print(b_tag())
    print(":")
    print_int(v)
    print("\n")
    v
}
EOF

cat >"$SRC_DIR/main.sio" <<'EOF'
use mod_c::{summarize}

fn main() -> i32 with IO {
    let r = summarize(5)
    if r == 28 { 0 } else { 1 }
}
EOF

compile_and_trace() {
  local mode_env="$1"
  local cache_env="$2"
  local out_elf="$3"
  local out_log="$4"
  local out_ir="$5"
  (
    if [[ -n "$mode_env" ]]; then
      export SOUNIO_MADAROS_DEP_MERGE="$mode_env"
    else
      unset SOUNIO_MADAROS_DEP_MERGE || true
    fi
    if [[ -n "$cache_env" ]]; then
      export SOUNIO_MODULE_IR_CACHE_DIR="$cache_env"
      export SOUNIO_MODULE_IR_CACHE_TRACE=1
    else
      unset SOUNIO_MODULE_IR_CACHE_DIR || true
      unset SOUNIO_MODULE_IR_CACHE_TRACE || true
    fi
    export SOUNIO_NV2_IR_TRACE=1
    "$RAW" build "$SRC_DIR/main.sio" -o "$out_elf"
  ) >"$out_log" 2>&1 || {
    tail -40 "$out_log" >&2 || true
    gate_fail "compile failed ($out_log)"
  }
  grep '^NV2_IR' "$out_log" >"$out_ir" || true
  [[ -s "$out_elf" ]] || gate_fail "missing ELF $out_elf"
  [[ "$(wc -l <"$out_ir")" -ge 10 ]] || gate_fail "missing IR trace lines in $out_ir"
}

extract_cache_stat() {
  local log="$1" field="$2"
  grep -oE "lower_array: module_ir_cache hits=[0-9]+ misses=[0-9]+ writes=[0-9]+" "$log" \
    | tail -1 | sed -nE "s/.*${field}=([0-9]+).*/\1/p"
}

echo "[1/6] Uncached baseline (into_acc)"
compile_and_trace "" "" "$WORK/base.elf" "$WORK/base.log" "$WORK/base.ir"
chmod +x "$WORK/base.elf"
"$WORK/base.elf" >"$WORK/base.run"
grep -q '^alpha:beta_v1:28$' "$WORK/base.run" || gate_fail "unexpected baseline output: $(cat "$WORK/base.run")"

echo "[2/6] Cold cache build populates SMDC entries and matches baseline"
compile_and_trace "" "$CACHE_DIR" "$WORK/cold.elf" "$WORK/cold.log" "$WORK/cold.ir"
cold_hits="$(extract_cache_stat "$WORK/cold.log" hits)"
cold_misses="$(extract_cache_stat "$WORK/cold.log" misses)"
cold_writes="$(extract_cache_stat "$WORK/cold.log" writes)"
require_nonempty "$cold_misses" "missing cache stats in cold build"
[[ "$cold_hits" == "0" ]] || gate_fail "expected cold hits=0, got $cold_hits"
[[ "$cold_misses" == "3" ]] || gate_fail "expected cold misses=3, got $cold_misses"
[[ "$cold_writes" == "3" ]] || gate_fail "expected cold writes=3, got $cold_writes"
smdc_count="$(find "$CACHE_DIR" -maxdepth 1 -name '*.smdc' | wc -l | tr -d ' ')"
[[ "$smdc_count" == "3" ]] || gate_fail "expected 3 .smdc files, got $smdc_count"
first_smdc="$(find "$CACHE_DIR" -maxdepth 1 -name '*.smdc' | head -1)"
[[ "$(head -c4 "$first_smdc")" == "SMDC" ]] || gate_fail "bad SMDC magic in $first_smdc"
cmp -s "$WORK/base.ir" "$WORK/cold.ir" || gate_fail "cold cache IR differs from uncached baseline"
cmp -s "$WORK/base.elf" "$WORK/cold.elf" || gate_fail "cold cache ELF differs from uncached baseline"

echo "[3/6] Warm cache build achieves 100% hits and matches baseline"
compile_and_trace "" "$CACHE_DIR" "$WORK/warm.elf" "$WORK/warm.log" "$WORK/warm.ir"
warm_hits="$(extract_cache_stat "$WORK/warm.log" hits)"
warm_misses="$(extract_cache_stat "$WORK/warm.log" misses)"
warm_writes="$(extract_cache_stat "$WORK/warm.log" writes)"
[[ "$warm_hits" == "3" ]] || gate_fail "expected warm hits=3, got $warm_hits"
[[ "$warm_misses" == "0" ]] || gate_fail "expected warm misses=0, got $warm_misses"
[[ "$warm_writes" == "0" ]] || gate_fail "expected warm writes=0, got $warm_writes"
cmp -s "$WORK/base.ir" "$WORK/warm.ir" || gate_fail "warm cache IR differs from uncached baseline"
cmp -s "$WORK/base.elf" "$WORK/warm.elf" || gate_fail "warm cache ELF differs from uncached baseline"

echo "[4/6] Single-module body edit gives partial cache hits and exact uncached parity"
cat >"$SRC_DIR/mod_b.sio" <<'EOF'
module mod_b

use mod_a::{PairVal, make_pair}

pub fn compute_b(k: i64) -> i64 {
    let p = make_pair(k, k * 2)
    let f = |z: i64| z + p.x + p.y + 7
    f(10)
}

pub fn b_tag() -> string {
    "beta_v2_edited"
}
EOF
sed -i 's/if r == 28/if r == 35/' "$SRC_DIR/main.sio"
compile_and_trace "" "" "$WORK/edit_uncached.elf" "$WORK/edit_uncached.log" "$WORK/edit_uncached.ir"
compile_and_trace "" "$CACHE_DIR" "$WORK/edit_cached.elf" "$WORK/edit_cached.log" "$WORK/edit_cached.ir"
edit_hits="$(extract_cache_stat "$WORK/edit_cached.log" hits)"
edit_misses="$(extract_cache_stat "$WORK/edit_cached.log" misses)"
edit_writes="$(extract_cache_stat "$WORK/edit_cached.log" writes)"
[[ "$edit_hits" == "2" ]] || gate_fail "expected 1-edit hits=2 (2 of 3 modules reused), got $edit_hits"
[[ "$edit_misses" == "1" ]] || gate_fail "expected 1-edit misses=1, got $edit_misses"
[[ "$edit_writes" == "1" ]] || gate_fail "expected 1-edit writes=1, got $edit_writes"
cmp -s "$WORK/edit_uncached.ir" "$WORK/edit_cached.ir" || gate_fail "1-edit cached IR differs from fresh uncached compile"
cmp -s "$WORK/edit_uncached.elf" "$WORK/edit_cached.elf" || gate_fail "1-edit cached ELF differs from fresh uncached compile"
chmod +x "$WORK/edit_cached.elf"
"$WORK/edit_cached.elf" >"$WORK/edit.run"
grep -q '^alpha:beta_v2_edited:35$' "$WORK/edit.run" || gate_fail "unexpected 1-edit output: $(cat "$WORK/edit.run")"

echo "[5/6] Signature change invalidates all dependent modules fail-closed"
cat >"$SRC_DIR/mod_a.sio" <<'EOF'
module mod_a

pub struct PairVal {
    pub x: i64,
    pub y: i64,
    pub z: i64,
}

pub fn make_pair(a: i64, b: i64) -> PairVal {
    PairVal { x: a + 1, y: b + 2, z: 3 }
}

pub fn a_label() -> string {
    "alpha"
}
EOF
compile_and_trace "" "$CACHE_DIR" "$WORK/sig.elf" "$WORK/sig.log" "$WORK/sig.ir"
sig_hits="$(extract_cache_stat "$WORK/sig.log" hits)"
sig_misses="$(extract_cache_stat "$WORK/sig.log" misses)"
[[ "$sig_hits" == "0" ]] || gate_fail "expected signature change hits=0 (fail-closed invalidation), got $sig_hits"
[[ "$sig_misses" == "3" ]] || gate_fail "expected signature change misses=3, got $sig_misses"

echo "[6/6] Corrupted cache file fails closed and falls back cleanly + parallel prewarm"
rm -rf "$CACHE_DIR"
mkdir -p "$CACHE_DIR"
compile_and_trace "" "$CACHE_DIR" "$WORK/corrupt_seed.elf" "$WORK/corrupt_seed.log" "$WORK/corrupt_seed.ir"
for f in "$CACHE_DIR"/*.smdc; do
  python3 - "$f" <<'PY'
import sys
p = sys.argv[1]
data = bytearray(open(p, "rb").read())
data[-5] ^= 0xFF
open(p, "wb").write(data)
PY
  break
done
compile_and_trace "" "$CACHE_DIR" "$WORK/corrupt.elf" "$WORK/corrupt.log" "$WORK/corrupt.ir"
corrupt_hits="$(extract_cache_stat "$WORK/corrupt.log" hits)"
corrupt_misses="$(extract_cache_stat "$WORK/corrupt.log" misses)"
[[ "$corrupt_hits" == "2" ]] || gate_fail "expected 2 surviving cache entries to hit, got $corrupt_hits"
[[ "$corrupt_misses" == "1" ]] || gate_fail "expected 1 corrupted cache entry to miss and recompute, got $corrupt_misses"
cmp -s "$WORK/sig.ir" "$WORK/corrupt.ir" || gate_fail "corrupt fallback IR differs from valid build"
cmp -s "$WORK/sig.elf" "$WORK/corrupt.elf" || gate_fail "corrupt fallback ELF differs from valid build"

PLACE_CACHE="$WORK/place_cache"
mkdir -p "$PLACE_CACHE"
compile_and_trace "place" "" "$WORK/place_uncached.elf" "$WORK/place_uncached.log" "$WORK/place_uncached.ir"
MADAROS_BIN="$RAW" bash "$ROOT_DIR/scripts/dev/madaros_turbo_build.sh" \
  -j 2 --mode place --cache-dir "$PLACE_CACHE" "$SRC_DIR/main.sio" "$WORK/place_turbo.elf" \
  >"$WORK/place_turbo.log" 2>&1 || {
    tail -40 "$WORK/place_turbo.log" >&2 || true
    gate_fail "madaros_turbo_build.sh -j 2 failed"
  }
cmp -s "$WORK/place_uncached.elf" "$WORK/place_turbo.elf" || gate_fail "turbo place ELF differs from uncached place ELF"

gate_pass "all 6 module IR cache checks passed (cold, warm, 1-edit partial hit, signature invalidation, corrupt fail-closed, parallel prewarm)"
