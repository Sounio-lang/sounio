#!/usr/bin/env bash
# madaros_f128_f256_v0f6_softfloat_mul_div_gate.sh — V0-F.6 / KL-15a general f256 mul/div in sio.
#
# Spec: docs/architecture/F128_F256_LADDER.md §V0-F (V0-F.6 slice)
# Semantic-Lane-ID: WS-G-V0E-STDLIB-GUM-SURFACE
# Claim clock: ADR-008 / ADR-009 — oracle_class=sounio_native_expected
#
# V0-F.6 green (this gate):
#   - Seed-run IEEE binary256 mul/div in stdlib/math/softfloat_f256.sio
#   - Madaros-run of the same F256Bits smoke (not language f256 ops)
#   - Exact product/quotient cases (2*3, 3/2, half*half) and an RNE
#     tie-to-even product ((1+2^-236)*1.5)
#   - Anti-f64 cases ((1+tiny)^2 ≠ 1, (1+tiny)(1-tiny) ≠ 1, 1/(1+tiny) ≠ 1)
#     with native hex expecteds; (1/3)*3 == 1
#   - Specials (0*inf, x/0, 0/0, inf/inf, signed zeros) and subnormal /
#     overflow / underflow edges
#   - Language f256 Madaros compile still fail-closed (V0-E.4.1)
#
# Explicitly NOT claimed:
#   - Language `f256` Madaros-run desugar (still V0-E.4.1 sentinel)
#   - sqrt, print_f256 builtin, GUM / MeasuredF256 / Knowledge<f256>
#   - f256 fields / params / arrays
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
# shellcheck source=../lib/classify_compile.sh
source "$ROOT_DIR/scripts/lib/classify_compile.sh"

unset SOUC_BIN SOUNIO_SOUC_BIN || true
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"

SOUC="${MADAROS_RAW_BIN:-${SOUC:-$ROOT_DIR/bin/souc}}"
SEED_COMPILER="$(realpath "${SOUNIO_F128_SEED_COMPILER:-$ROOT_DIR/bin/souc-lean-single-x86_64}")"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/f256-ladder-v0f6.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

PASS=0
FAIL=0
FAILURES=()
note_pass() { PASS=$((PASS+1)); echo "PASS $1"; }
note_fail() { FAIL=$((FAIL+1)); FAILURES+=("$1"); echo "FAIL $1" >&2; }

echo "=== madaros_f128_f256_ladder_gate stage=v0f6 ==="
echo "slice=v0f6_general_f256_softfloat_mul_div"
echo "claim_clock=sounio_native_expected"
echo "adr=ADR-008+ADR-009"
echo "seed_elf=$SEED_COMPILER"

NATIVE_EXPECT=(
  "wire_sq=a48ee6e418ec7837:88d754d3070a20f0:000005e728432490:3ffff00000000000"
  "wire_diff=863a73b9b8a7698a:fffffee93d9d888a:ffffffffffffffff:3fffefffffffffff"
  "wire_recip=92196b51e60f1421:7728accf1c89923f:fffffa18d7bcdb6f:3fffefffffffffff"
  "wire_third=5555555555555555:5555555555555555:5555555555555555:3fffd55555555555"
)

SF=stdlib/math/softfloat_f256.sio
WF=stdlib/math/wide_float.sio
if [[ -f "$SF" ]] \
  && grep -Fq 'pub fn f256_bits_soft_mul' "$SF" \
  && grep -Fq 'pub fn f256_bits_soft_div' "$SF" \
  && grep -Fq 'IEEE binary256 multiplication' "$SF" \
  && grep -Fq 'V0-F.6' "$SF" \
  && grep -Fq 'V0-F.5' "$SF" \
  && grep -Fq 'V0-F.6' "$WF" \
  && ! grep -Fq 'f256_bits_soft_mul' "$WF"; then
  note_pass "stdlib_softfloat_f256_mul_div_api_present_not_in_wide_float"
else
  note_fail "stdlib_softfloat_f256_mul_div_api_missing_or_collides_with_wide_float"
fi

SMOKE=tests/run-pass/f256_v0f6_softfloat_mul_div.sio
if grep -Fq 'use math::softfloat_f256::' "$SMOKE" \
  && grep -Fq 'f256_bits_soft_mul' "$SMOKE" \
  && grep -Fq 'f256_bits_soft_div' "$SMOKE" \
  && ! grep -Fq 'fn f256_bits_soft_mul' "$SMOKE"; then
  note_pass "smoke_imports_stdlib_softfloat_not_local_copy"
else
  note_fail "smoke_must_import_stdlib_softfloat"
fi

ELF="$TMP_DIR/smoke.elf"
BLOG="$TMP_DIR/build.log"
RLOG="$TMP_DIR/run.log"

if [[ ! -x "$SEED_COMPILER" ]]; then
  note_fail "seed_missing"
elif [[ "$(head -c2 "$SEED_COMPILER" 2>/dev/null)" == '#!' ]]; then
  note_fail "seed_is_wrapper_not_elf"
else
  set +e
  "$SEED_COMPILER" "$ROOT_DIR/$SMOKE" "$ELF" >"$BLOG" 2>&1
  b_rc=$?
  set -e
  if [[ "$b_rc" -ne 0 || ! -f "$ELF" ]]; then
    note_fail "seed_build_v0f6_smoke"
    tail -40 "$BLOG" >&2 || true
  else
    chmod +x "$ELF"
    set +e
    "$ELF" >"$RLOG" 2>&1
    r_rc=$?
    set -e
    if [[ "$r_rc" -ne 0 ]] || ! grep -Fq 'PASS f256_v0f6_softfloat_mul_div' "$RLOG"; then
      note_fail "seed_run_v0f6_smoke"
      cat "$RLOG" >&2 || true
    else
      note_pass "seed_run_v0f6_smoke"
      for want in "${NATIVE_EXPECT[@]}"; do
        if grep -Fq "$want" "$RLOG"; then
          note_pass "native_hex:${want%%=*}"
        else
          note_fail "native_hex_mismatch:${want%%=*}"
          echo "want $want" >&2
          cat "$RLOG" >&2 || true
        fi
      done
    fi
  fi
fi

# Language f256 compile remains fail-closed
REFUSE_SENTINEL='f128/f256 Madaros-run softfloat lowering is not implemented (V0-E.4.1 fail-closed; no f64 greenwash)'
language_f256_expect_refusal() {
  local rc="$1" log="$2" out="$3"
  if [[ -e "$out" || -L "$out" ]]; then
    SOUNIO_CC_CLASS="REFUSED_WITH_ARTIFACT"
    SOUNIO_CC_DETAIL="output_artifact_exists:$out"
    return 1
  fi
  sounio_expect_refusal "$rc" "$log" "$out" "$REFUSE_SENTINEL"
}

language_f256_refusal_self_test() {
  local log="$TMP_DIR/refusal-selftest.log"
  local out="$TMP_DIR/refusal-selftest.elf"
  printf 'error: %s\n' "$REFUSE_SENTINEL" >"$log"
  : >"$out"
  if language_f256_expect_refusal 1 "$log" "$out"; then
    note_fail "language_f256_refusal_accepts_empty_artifact"
  else
    note_pass "language_f256_refusal_rejects_empty_artifact"
  fi
  rm -f "$out"
  if language_f256_expect_refusal 1 "$log" "$out"; then
    note_pass "language_f256_refusal_accepts_clean_sentinel"
  else
    note_fail "language_f256_refusal_rejects_clean_sentinel"
  fi
}

cat >"$TMP_DIR/lang_f256_arith.sio" <<'EOF'
fn main() -> i32 with IO, Mut, Panic, Div {
    let x: f256 = 1.0
    let y: f256 = 2.0
    let z: f256 = x * y
    return 0
}
EOF

language_f256_refusal_self_test

if [[ -x "$SOUC" ]]; then
  lang_rc=0
  sounio_capture_rc lang_rc "$TMP_DIR/lang.compile.log" -- \
    "$SOUC" compile "$TMP_DIR/lang_f256_arith.sio" -o "$TMP_DIR/lang.elf"
  if language_f256_expect_refusal "$lang_rc" "$TMP_DIR/lang.compile.log" "$TMP_DIR/lang.elf"; then
    note_pass "language_f256_arith_still_fail_closed"
  else
    note_fail "language_f256_arith_fail_closed_regression"
    echo "refusal: $(sounio_refusal_reason)" >&2
    tail -30 "$TMP_DIR/lang.compile.log" >&2 || true
  fi

  set +e
  "$SOUC" run "$SMOKE" >"$TMP_DIR/madaros.run.log" 2>&1
  m_rc=$?
  set -e
  if [[ "$m_rc" -eq 0 ]] && grep -Fq 'PASS f256_v0f6_softfloat_mul_div' "$TMP_DIR/madaros.run.log"; then
    note_pass "madaros_run_v0f6_f256bits_softfloat"
    for want in "${NATIVE_EXPECT[@]}"; do
      if grep -Fq "$want" "$TMP_DIR/madaros.run.log"; then
        note_pass "madaros_native_hex:${want%%=*}"
      else
        note_fail "madaros_native_hex_mismatch:${want%%=*}"
      fi
    done
  else
    note_fail "madaros_run_v0f6_f256bits_softfloat"
    tail -40 "$TMP_DIR/madaros.run.log" >&2 || true
  fi
else
  note_fail "souc_missing_for_fail_closed"
fi

echo "NOTE v0f6_deferred language_desugar=pending fields_params_arrays=pending print_builtin=pending gum=pending MeasuredF256=pending sqrt=pending"
echo "NOTE adr009 python_softfloat=not_claim_clock rust=not_claim_clock"

echo "---"
echo "PASS_COUNT=$PASS"
echo "FAIL_COUNT=$FAIL"
if [[ "$FAIL" -eq 0 ]]; then
  echo "PASS f128_f256_v0f6_softfloat_mul_div general=ieee754_mul_div anti_f64=green madaros_run=f256bits language_desugar=deferred claim_clock=sounio_native_expected"
  echo "PASS madaros_f128_f256_ladder_gate stage=v0f6"
  exit 0
fi
echo "FAIL madaros_f128_f256_ladder_gate stage=v0f6" >&2
for f in "${FAILURES[@]}"; do echo "  - $f" >&2; done
exit 1