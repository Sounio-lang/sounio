#!/usr/bin/env bash
# scripts/ci/sc_generic_core_lint_gate.sh
#
# Cross-validates Generic Sounio Core (SCG) Lint across up to 4 independent engines:
#   1. Native Sounio: tools/sc_lint/sc_lint.sio (always required)
#   2. C++23 twin:    tests/oracles/sc_generic/sc_lint_twin.cpp (always required, -Werror)
#   3. OCaml twin:    tools/sc_lint_ml/ (auto-detected; required if SC_LINT_REQUIRE_3WAY=1 or SC_LINT_REQUIRE_4WAY=1)
#   4. Lean 4 kernel: formal/.lake/build/bin/sc-core-check (auto-detected; required if SC_LINT_REQUIRE_4WAY=1)
#
# Corpus:
#   - tests/sc_generic/*.scg            (97 shared witnesses)
#   - demos/anniversary_year1/scg/*.scg (5 clinical witnesses C1..C5)
#   - tools/sc_lint_ml/selftest/*.scg   (7 verdict witnesses + unrepresentable_name R2 test)
#   - Malformed-wire negative control   (exit 2 on Sounio, C++23, and OCaml)
#   - C5 live sabotage flip             (typed num -> refused E314 on all active engines)
#
# Usage:
#   bash scripts/ci/sc_generic_core_lint_gate.sh [--require-3way | --require-4way]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

. "$ROOT/scripts/lib/gate_assert.sh"
gate_name "sc_generic_core_lint_gate"

REQUIRE_3WAY="${SC_LINT_REQUIRE_3WAY:-0}"
REQUIRE_4WAY="${SC_LINT_REQUIRE_4WAY:-0}"
for arg in "$@"; do
    case "$arg" in
        --require-3way) REQUIRE_3WAY=1 ;;
        --require-4way) REQUIRE_4WAY=1; REQUIRE_3WAY=1 ;;
        -h|--help)
            sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            gate_fail "unknown argument: $arg"
            ;;
    esac
done

SOUC="./bin/souc"
SIO_SRC="tools/sc_lint/sc_lint.sio"
CPP_SRC="tests/oracles/sc_generic/sc_lint_twin.cpp"
CORPUS_DIRS=("tests/sc_generic" "demos/anniversary_year1/scg")
SELFTEST_DIR="tools/sc_lint_ml/selftest"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/sc-generic-lint-gate.XXXXXX")"
cleanup() { rm -rf -- "$TMP"; }
trap cleanup EXIT

SIO_BIN="$TMP/sc_lint"
CPP_BIN="$TMP/sc_lint_twin"

"$SOUC" compile "$SIO_SRC" -o "$SIO_BIN" >"$TMP/sio_build.log" 2>&1 || {
    cat "$TMP/sio_build.log" >&2
    gate_fail "failed to compile $SIO_SRC"
}
g++ -std=c++23 -O2 -Wall -Wextra -Werror "$CPP_SRC" -o "$CPP_BIN"

ENGINES=("sounio" "cpp23")
HAS_OCAML=0
ML_BIN=""
HAS_LEAN=0
LEAN_BIN="$ROOT/formal/.lake/build/bin/sc-core-check"

# Detect OCaml + dune toolchain (prefer PATH, then ~/.opam/uneq-loom/bin, then opam env)
if ! command -v dune >/dev/null 2>&1 && [[ -x "$HOME/.opam/uneq-loom/bin/dune" ]]; then
    export PATH="$HOME/.opam/uneq-loom/bin:$PATH"
fi
if ! command -v dune >/dev/null 2>&1 && command -v opam >/dev/null 2>&1; then
    eval "$(opam env 2>/dev/null)" || true
fi
if command -v dune >/dev/null 2>&1 && command -v ocamlc >/dev/null 2>&1; then
    mkdir -p "$TMP/ml_build"
    dune build --root "$ROOT/tools/sc_lint_ml" --build-dir "$TMP/ml_build" ./sc_lint_ml.exe >"$TMP/ml_build.log" 2>&1 || {
        cat "$TMP/ml_build.log" >&2
        gate_fail "failed to build tools/sc_lint_ml"
    }
    ML_BIN="$TMP/ml_build/default/sc_lint_ml.exe"
    [[ -x "$ML_BIN" ]] || gate_fail "dune built no executable at $ML_BIN"
    HAS_OCAML=1
    ENGINES+=("ocaml")
elif [[ "$REQUIRE_3WAY" == "1" || "$REQUIRE_4WAY" == "1" ]]; then
    gate_fail "SC_LINT_REQUIRE_3WAY/4WAY=1 but dune/ocamlc not available"
fi

# Detect Lean 4 sc-core-check binary
if [[ ! -x "$LEAN_BIN" && "$REQUIRE_4WAY" == "1" ]]; then
    LAKE_BIN=""
    if command -v lake >/dev/null 2>&1; then
        LAKE_BIN="$(command -v lake)"
    elif [[ -x "$HOME/.elan/bin/lake" ]]; then
        LAKE_BIN="$HOME/.elan/bin/lake"
    fi
    if [[ -n "$LAKE_BIN" ]]; then
        (cd "$ROOT/formal" && "$LAKE_BIN" build sc-core-check >"$TMP/lean_build.log" 2>&1) || {
            cat "$TMP/lean_build.log" >&2
            gate_fail "failed to build Lean sc-core-check"
        }
    fi
fi
if [[ -x "$LEAN_BIN" ]]; then
    HAS_LEAN=1
    ENGINES+=("lean4")
elif [[ "$REQUIRE_4WAY" == "1" ]]; then
    gate_fail "SC_LINT_REQUIRE_4WAY=1 but $LEAN_BIN not found/executable"
fi

engine_bin() {
    case "$1" in
        sounio) printf '%s' "$SIO_BIN" ;;
        cpp23)  printf '%s' "$CPP_BIN" ;;
        ocaml)  printf '%s' "$ML_BIN" ;;
        lean4)  printf '%s' "$LEAN_BIN" ;;
    esac
}

check_witness_all() {
    local scg="$1"
    local exp="$2"
    local eng bin rc
    for eng in "${ENGINES[@]}"; do
        bin="$(engine_bin "$eng")"
        set +e
        "$bin" "$scg" >"$TMP/${eng}.out" 2>"$TMP/${eng}.err"
        rc=$?
        set -e
        if [[ "$rc" -ne 0 ]]; then
            cat "$TMP/${eng}.err" >&2 || true
            gate_fail "NONZERO EXIT [$eng] on $scg: rc=$rc"
        fi
        if ! cmp -s "$TMP/${eng}.out" "$exp"; then
            echo "MISMATCH [$eng] on $scg" >&2
            echo "  got:  $(cat "$TMP/${eng}.out")" >&2
            echo "  want: $(cat "$exp")" >&2
            gate_fail "verdict mismatch [$eng] on $scg"
        fi
    done
    # Cross-engine byte equality
    local base_eng="${ENGINES[0]}"
    for eng in "${ENGINES[@]:1}"; do
        if ! cmp -s "$TMP/${base_eng}.out" "$TMP/${eng}.out"; then
            gate_fail "CROSS-ENGINE DIVERGENCE ($base_eng vs $eng) on $scg"
        fi
    done
}

total=0
matched=0

for dir in "${CORPUS_DIRS[@]}"; do
    shopt -s nullglob
    for scg in "$dir"/*.scg; do
        exp="${scg%.scg}.expect"
        [[ -f "$exp" ]] || gate_fail "MISSING EXPECT: $exp"
        total=$((total + 1))
        check_witness_all "$scg" "$exp"
        matched=$((matched + 1))
    done
    shopt -u nullglob
done

require_eq() {
    local actual="$1" expected="$2" subject="$3"
    require_nonempty "$actual" "$subject came back empty"
    [[ "$actual" -eq "$expected" ]] || gate_fail "$subject: got $actual (expected $expected)"
}

require_eq "$total" 102 "shared + clinical witness count"

# Include tools/sc_lint_ml/selftest/*.scg (7 verdict witnesses + unrepresentable_name R2)
selftest_verdicts=0
r2_checked=0
shopt -s nullglob
for scg in "$SELFTEST_DIR"/*.scg; do
    exp="${scg%.scg}.expect"
    [[ -f "$exp" ]] || gate_fail "MISSING SELFTEST EXPECT: $exp"
    want="$(cat "$exp")"
    require_nonempty "$want" "selftest expect $exp"
    if [[ "$want" == "exit 2" ]]; then
        r2_checked=$((r2_checked + 1))
        # OCaml native-int refuses unrepresentable N with exit 2 and empty stdout.
        if [[ "$HAS_OCAML" -eq 1 ]]; then
            set +e
            "$ML_BIN" "$scg" >"$TMP/ml_r2.out" 2>"$TMP/ml_r2.err"
            ml_rc=$?
            set -e
            if [[ "$ml_rc" -ne 2 || -s "$TMP/ml_r2.out" ]]; then
                gate_fail "R2 REFUSAL FAIL [ocaml] on $scg: rc=$ml_rc stdout='$(cat "$TMP/ml_r2.out")'"
            fi
        fi
        # Arbitrary-precision engines (sounio, cpp23, lean4) must agree on the exact verdict.
        printf 'typed K[{};{q99999999999999999999999};[q99999999999999999999999:1]]\n' >"$TMP/r2_bigint.expect"
        for eng in "${ENGINES[@]}"; do
            [[ "$eng" == "ocaml" ]] && continue
            bin="$(engine_bin "$eng")"
            set +e
            "$bin" "$scg" >"$TMP/${eng}.r2.out" 2>"$TMP/${eng}.r2.err"
            rc=$?
            set -e
            if [[ "$rc" -ne 0 ]] || ! cmp -s "$TMP/${eng}.r2.out" "$TMP/r2_bigint.expect"; then
                gate_fail "R2 BIGINT MISMATCH [$eng] on $scg: rc=$rc got='$(cat "$TMP/${eng}.r2.out")'"
            fi
        done
    else
        selftest_verdicts=$((selftest_verdicts + 1))
        total=$((total + 1))
        check_witness_all "$scg" "$exp"
        matched=$((matched + 1))
    fi
done
shopt -u nullglob

require_eq "$selftest_verdicts" 7 "sc_lint_ml selftest verdict count"
require_eq "$r2_checked" 1 "unrepresentable_name R2 witness count"
require_eq "$total" 109 "total verdict witness count"
require_eq "$matched" 109 "matched verdict witness count"

# Malformed-wire negative control: exit 2 with empty stdout on Sounio, C++23, and OCaml
# (Lean sc-core-check treats malformed headers as refused E315.)
MALFORMED="$TMP/malformed.scg"
printf '# BAD_HEADER\nrun 0\n' >"$MALFORMED"
for eng in "${ENGINES[@]}"; do
    [[ "$eng" == "lean4" ]] && continue
    bin="$(engine_bin "$eng")"
    set +e
    "$bin" "$MALFORMED" >"$TMP/${eng}.mal.out" 2>"$TMP/${eng}.mal.err"
    rc=$?
    set -e
    if [[ "$rc" -ne 2 || -s "$TMP/${eng}.mal.out" ]]; then
        gate_fail "MALFORMED WIRE CONTROL FAIL [$eng]: expected rc=2 & empty stdout, got rc=$rc stdout='$(cat "$TMP/${eng}.mal.out")'"
    fi
done

# Sabotage test: mutate C5's gauss(2,50) argument to an unreleased knight argument
# and verify ALL active engines flip from "typed num" to "refused E314".
C5="demos/anniversary_year1/scg/C5_vanco_precise_generic_gate_admitted.scg"
SAB="$TMP/sabotage_c5.scg"
sed 's/gauss(2,50)/knight(10,-2,4,quantity)/' "$C5" >"$SAB"
if cmp -s "$C5" "$SAB"; then
    gate_fail "SABOTAGE MUTATION FAILED: input unchanged"
fi
printf 'refused E314\n' >"$TMP/sabotage.expect"
check_witness_all "$SAB" "$TMP/sabotage.expect"

engines_csv="$(IFS=,; echo "${ENGINES[*]}")"
echo "SC_GENERIC_CORE_LINT_GATE_OK (${matched}/${total} verdict witnesses matched + R2 + malformed + sabotage; engines=${engines_csv})"
