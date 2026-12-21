#!/usr/bin/env bash
# Regression gate for Horizon16 Madaros Sub-60s Turbo v2:
# - Shared preflight (no duplicate parse/typecheck)
# - SMDC v2 compact payload + SMDC_MODE_SEED_ACC (3) + SMDC_MODE_TYPECHECK_CLEAN (4)
# - O(1) hash-indexed ir_module_finalize_merged_calls + MANGLED_METHOD_IDX parity & refusal
# - 100% bit-for-bit identical ELF SHA-256 across uncached, cold, warm, and TC-disabled builds
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
. "$ROOT_DIR/scripts/lib/gate_assert.sh"
gate_name "madaros_sub60s_turbo_v2_gate"
MADAROS="${SOUNIO_TURBO_V2_MADAROS:-${MADAROS_RAW_BIN:-$ROOT_DIR/bin/madaros}}"
WORK="$(mktemp -d /tmp/sounio-turbo-v2-gate.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

fail() {
  echo "[madaros-turbo-v2-gate] FAIL: $*" >&2
  exit 1
}

[[ -x "$MADAROS" ]] || fail "missing executable: $MADAROS"

CACHE_FILE="$ROOT_DIR/self-hosted/ir/module_cache.sio"
FRONTEND="$ROOT_DIR/self-hosted/compiler/module_frontend.sio"
MAIN="$ROOT_DIR/self-hosted/compiler/main.sio"
CHECK_MOD="$ROOT_DIR/self-hosted/check/mod.sio"

grep -Eq '^pub let SMDC_VERSION: i64 = (2|3)$' "$CACHE_FILE" || fail "unsupported SMDC version"
grep -Fq 'pub let SMDC_MODE_SEED_ACC: i64 = 3' "$CACHE_FILE" || fail "missing SMDC_MODE_SEED_ACC = 3"
grep -Fq 'pub let SMDC_MODE_TYPECHECK_CLEAN: i64 = 4' "$CACHE_FILE" || fail "missing SMDC_MODE_TYPECHECK_CLEAN = 4"
grep -Fq 'MANGLED_METHOD_IDX_' "$FRONTEND" || fail "missing MANGLED_METHOD_IDX hash table"
grep -Fq 'compiler_visibility_preflight_with_handoff' "$MAIN" || fail "missing preflight handoff"
grep -Fq 'smdc_try_hit_typecheck_clean' "$CHECK_MOD" || fail "missing typecheck verdict cache integration"

FIXTURE="$ROOT_DIR/tests/multimodule/madaros_imported_call_arity_13_main.sio"
[[ -f "$FIXTURE" ]] || fail "missing fixture: $FIXTURE"

CACHE_DIR="$WORK/smdc_cache"
mkdir -p "$CACHE_DIR"

# 1. Uncached compile + O(1) finalize verifier
uncached_elf="$WORK/uncached.elf"
uncached_log="$WORK/uncached.log"
SOUNIO_STDLIB_PATH="$ROOT_DIR/stdlib" \
SOUNIO_IR_FN_INDEX_VERIFY=1 \
  "$MADAROS" compile "$FIXTURE" -o "$uncached_elf" >"$uncached_log" 2>&1 || {
    cat "$uncached_log" >&2
    fail "uncached compile failed"
  }
if grep -Fq 'MERGE_FN_INDEX_DIVERGED' "$uncached_log"; then
  cat "$uncached_log" >&2
  fail "MERGE_FN_INDEX_DIVERGED detected during SOUNIO_IR_FN_INDEX_VERIFY=1"
fi
if grep -Fq 'MANGLED_METHOD_IDX_DIVERGED' "$uncached_log"; then
  cat "$uncached_log" >&2
  fail "MANGLED_METHOD_IDX_DIVERGED detected during SOUNIO_IR_FN_INDEX_VERIFY=1"
fi
uncached_sha="$(sha256sum "$uncached_elf" | awk '{print $1}')"
require_nonempty "$uncached_sha" "uncached ELF sha256"
chmod +x "$uncached_elf"
uncached_out="$("$uncached_elf")"
require_nonempty "$uncached_out" "uncached ELF output"

# 2. Cold SMDC v2 populate
cold_elf="$WORK/cold.elf"
cold_log="$WORK/cold.log"
SOUNIO_STDLIB_PATH="$ROOT_DIR/stdlib" \
SOUNIO_MODULE_IR_CACHE_DIR="$CACHE_DIR" \
SOUNIO_MODULE_IR_CACHE_TRACE=1 \
  "$MADAROS" compile "$FIXTURE" -o "$cold_elf" >"$cold_log" 2>&1 || {
    cat "$cold_log" >&2
    fail "cold SMDC v2 compile failed"
  }
cold_sha="$(sha256sum "$cold_elf" | awk '{print $1}')"
require_nonempty "$cold_sha" "cold ELF sha256"
[[ "$cold_sha" == "$uncached_sha" ]] || {
  cat "$cold_log" >&2
  fail "cold ELF sha256 mismatch: $cold_sha != $uncached_sha"
}
grep -Fq 'mode=seed' "$cold_log" || { cat "$cold_log" >&2; fail "cold log missing seed cache trace"; }
grep -Fq 'module_tc_cache:' "$cold_log" || { cat "$cold_log" >&2; fail "cold log missing module_tc_cache trace"; }
if grep -Fq 'write_fail' "$cold_log"; then
  cat "$cold_log" >&2
  fail "cold log reported module_ir_cache write_fail"
fi

# 3. Warm SMDC v2 hit (fast-warm clean frontend + seed + dep hits)
warm_elf="$WORK/warm.elf"
warm_log="$WORK/warm.log"
SOUNIO_STDLIB_PATH="$ROOT_DIR/stdlib" \
SOUNIO_MODULE_IR_CACHE_DIR="$CACHE_DIR" \
SOUNIO_MODULE_IR_CACHE_TRACE=1 \
  "$MADAROS" compile "$FIXTURE" -o "$warm_elf" >"$warm_log" 2>&1 || {
    cat "$warm_log" >&2
    fail "warm SMDC v2 compile failed"
  }
warm_sha="$(sha256sum "$warm_elf" | awk '{print $1}')"
require_nonempty "$warm_sha" "warm ELF sha256"
[[ "$warm_sha" == "$uncached_sha" ]] || {
  cat "$warm_log" >&2
  fail "warm ELF sha256 mismatch: $warm_sha != $uncached_sha"
}
grep -Fq 'module_ir_cache: hit mode=frontend' "$warm_log" || { cat "$warm_log" >&2; fail "warm log missing frontend fast-warm hit"; }
grep -Fq 'module_ir_cache: hit mode=seed' "$warm_log" || { cat "$warm_log" >&2; fail "warm log missing seed hit"; }
grep -Fq 'hits=' "$warm_log" || { cat "$warm_log" >&2; fail "warm log missing IR dep hit"; }
chmod +x "$warm_elf"
warm_out="$("$warm_elf")"
require_nonempty "$warm_out" "warm ELF output"
[[ "$warm_out" == "$uncached_out" ]] || fail "runtime output mismatch: $warm_out != $uncached_out"

# 3b. Opt-out SOUNIO_MODULE_FE_CACHE=0 falls back to preflight + module_tc_cache hit
nofe_elf="$WORK/nofe.elf"
nofe_log="$WORK/nofe.log"
SOUNIO_STDLIB_PATH="$ROOT_DIR/stdlib" \
SOUNIO_MODULE_IR_CACHE_DIR="$CACHE_DIR" \
SOUNIO_MODULE_FE_CACHE=0 \
SOUNIO_MODULE_IR_CACHE_TRACE=1 \
  "$MADAROS" compile "$FIXTURE" -o "$nofe_elf" >"$nofe_log" 2>&1 || {
    cat "$nofe_log" >&2
    fail "SOUNIO_MODULE_FE_CACHE=0 compile failed"
  }
nofe_sha="$(sha256sum "$nofe_elf" | awk '{print $1}')"
require_nonempty "$nofe_sha" "SOUNIO_MODULE_FE_CACHE=0 ELF sha256"
[[ "$nofe_sha" == "$uncached_sha" ]] || fail "SOUNIO_MODULE_FE_CACHE=0 ELF sha256 mismatch"
grep -Fq 'module_tc_cache: hit' "$nofe_log" || { cat "$nofe_log" >&2; fail "SOUNIO_MODULE_FE_CACHE=0 missing typecheck cache hit"; }

# 4. Opt-out SOUNIO_MODULE_TC_CACHE=0 parity
notc_elf="$WORK/notc.elf"
notc_log="$WORK/notc.log"
SOUNIO_STDLIB_PATH="$ROOT_DIR/stdlib" \
SOUNIO_MODULE_IR_CACHE_DIR="$CACHE_DIR" \
SOUNIO_MODULE_FE_CACHE=0 \
SOUNIO_MODULE_TC_CACHE=0 \
SOUNIO_MODULE_IR_CACHE_TRACE=1 \
  "$MADAROS" compile "$FIXTURE" -o "$notc_elf" >"$notc_log" 2>&1 || {
    cat "$notc_log" >&2
    fail "SOUNIO_MODULE_TC_CACHE=0 compile failed"
  }
notc_sha="$(sha256sum "$notc_elf" | awk '{print $1}')"
require_nonempty "$notc_sha" "SOUNIO_MODULE_TC_CACHE=0 ELF sha256"
[[ "$notc_sha" == "$uncached_sha" ]] || fail "SOUNIO_MODULE_TC_CACHE=0 ELF sha256 mismatch"
if grep -Fq 'module_tc_cache: hit' "$notc_log"; then
  cat "$notc_log" >&2
  fail "SOUNIO_MODULE_TC_CACHE=0 still hit typecheck cache"
fi

echo "MADAROS_SUB60S_TURBO_V2_GATE_OK sha256=$uncached_sha"
