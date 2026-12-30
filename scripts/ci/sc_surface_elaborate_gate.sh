#!/usr/bin/env bash
# scripts/ci/sc_surface_elaborate_gate.sh
#
# ADR-033 Slice-1 surface-to-SCG elaborator & E13 Layer-(a) coincidence gate.
#
# Compiles:
#   - tools/sc_elaborate/sc_elaborate.sio (native Sounio surface->SCG elaborator)
#   - tools/sc_lint/sc_lint.sio           (native Sounio Core Lint)
#   - tests/oracles/sc_generic/sc_lint_twin.cpp (independent C++23 twin)
#   - plus OCaml (tools/sc_lint_ml/) and Lean 4 (sc-core-check) when available
#     (OCaml required when SC_LINT_REQUIRE_3WAY=1 or --require-3way;
#      both OCaml and Lean 4 required when SC_LINT_REQUIRE_4WAY=1 or --require-4way).
#
# Verifies:
#   - 7 positive P1 + epistemic surface controls (incl. nested implicit generic inference)
#   - 5 negative E13/epistemic surface controls (N1, N2, N3, N4 turbofish -> E315;
#     N5 unreleased Knightian -> E314) matching `./bin/souc check` for N1..N4
#   - N4 unsolved phantom probe (`make()` without turbofish): sc_elaborate refuses
#     E315 before any dangling `?T` enters SCG
#   - Clinical surface gates patient_{a,b}_clinical_gate.sio -> E314 / typed num
#
# Usage:
#   bash scripts/ci/sc_surface_elaborate_gate.sh [--require-3way | --require-4way]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

. "$ROOT/scripts/lib/gate_assert.sh"
gate_name "sc_surface_elaborate_gate"

REQUIRE_3WAY="${SC_LINT_REQUIRE_3WAY:-0}"
REQUIRE_4WAY="${SC_LINT_REQUIRE_4WAY:-0}"
for arg in "$@"; do
    case "$arg" in
        --require-3way) REQUIRE_3WAY=1 ;;
        --require-4way) REQUIRE_4WAY=1; REQUIRE_3WAY=1 ;;
        -h|--help)
            sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) gate_fail "unknown argument: $arg" ;;
    esac
done

SOUC="./bin/souc"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/sc-surface-elab-gate.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT

ELAB_BIN="$TMP/sc_elaborate"
SIO_LINT="$TMP/sc_lint"
CPP_LINT="$TMP/sc_lint_twin"

"$SOUC" compile tools/sc_elaborate/sc_elaborate.sio -o "$ELAB_BIN" >"$TMP/elab_build.log" 2>&1 || {
    cat "$TMP/elab_build.log" >&2
    gate_fail "failed to compile tools/sc_elaborate/sc_elaborate.sio"
}
"$SOUC" compile tools/sc_lint/sc_lint.sio -o "$SIO_LINT" >"$TMP/lint_build.log" 2>&1 || {
    cat "$TMP/lint_build.log" >&2
    gate_fail "failed to compile tools/sc_lint/sc_lint.sio"
}
g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/sc_generic/sc_lint_twin.cpp -o "$CPP_LINT"

ENGINES=("sounio" "cpp23")
ML_BIN=""
LEAN_BIN="$ROOT/formal/.lake/build/bin/sc-core-check"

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
    [[ -x "$ML_BIN" ]] || gate_fail "missing OCaml binary $ML_BIN"
    ENGINES+=("ocaml")
elif [[ "$REQUIRE_3WAY" == "1" || "$REQUIRE_4WAY" == "1" ]]; then
    gate_fail "SC_LINT_REQUIRE_3WAY/4WAY=1 but dune/ocamlc not available"
fi

if [[ -x "$LEAN_BIN" ]]; then
    ENGINES+=("lean4")
elif [[ "$REQUIRE_4WAY" == "1" ]]; then
    gate_fail "SC_LINT_REQUIRE_4WAY=1 but $LEAN_BIN not found/executable"
fi

engine_bin() {
    case "$1" in
        sounio) printf '%s' "$SIO_LINT" ;;
        cpp23)  printf '%s' "$CPP_LINT" ;;
        ocaml)  printf '%s' "$ML_BIN" ;;
        lean4)  printf '%s' "$LEAN_BIN" ;;
    esac
}

verify_scg_all() {
    local label="$1"
    local scg="$2"
    local want="$3"
    local eng bin got rc
    for eng in "${ENGINES[@]}"; do
        bin="$(engine_bin "$eng")"
        set +e
        got="$("$bin" "$scg" 2>"$TMP/${label}.${eng}.err")"
        rc=$?
        set -e
        if [[ "$rc" -ne 0 ]]; then
            cat "$TMP/${label}.${eng}.err" >&2 || true
            gate_fail "[$label] engine=$eng exited rc=$rc on $scg"
        fi
        require_nonempty "$got" "[$label] engine=$eng empty verdict"
        if [[ "$got" != "$want" ]]; then
            echo "[$label] elaborated SCG:" >&2
            cat "$scg" >&2
            gate_fail "[$label] engine=$eng got '$got' (want '$want')"
        fi
    done
}

cases=0
elab_case() {
    local label="$1"
    local want_prefix="$2"
    local souc_expect="$3" # "ok", "E315", or "skip"
    shift 3
    local scg="$TMP/${label}.scg"
    local rc=0
    set +e
    "$ELAB_BIN" "$@" >"$scg" 2>"$TMP/${label}.elab.err"
    rc=$?
    set -e
    if [[ "$rc" -ne 0 ]]; then
        cat "$TMP/${label}.elab.err" >&2 || true
        gate_fail "[$label] sc_elaborate exited rc=$rc"
    fi
    require_nonempty_file "$scg" "[$label] sc_elaborate produced empty output"

    if [[ "$want_prefix" == "elab_refused E315" ]]; then
        local elab_out
        elab_out="$(cat "$scg")"
        [[ "$elab_out" == "refused E315" ]] || gate_fail "[$label] expected elaborator 'refused E315', got: $elab_out"
        echo "  PASS [$label]: sc_elaborate -> refused E315 (no dangling ?T emitted)"
    else
        verify_scg_all "$label" "$scg" "$want_prefix"
        echo "  PASS [$label]: sc_elaborate -> SCG -> ${#ENGINES[@]}-way == '$want_prefix'"
    fi

    if [[ "$souc_expect" != "skip" ]]; then
        local entry="${@: -1}"
        set +e
        "$SOUC" check "$entry" >"$TMP/${label}.souc.log" 2>&1
        local src_rc=$?
        set -e
        if [[ "$souc_expect" == "ok" ]]; then
            grep -qF "check: OK" "$TMP/${label}.souc.log" || {
                cat "$TMP/${label}.souc.log" >&2
                gate_fail "[$label] souc check failed on positive control $entry (rc=$src_rc)"
            }
        else
            grep -qE "error\[${souc_expect}\]" "$TMP/${label}.souc.log" || {
                cat "$TMP/${label}.souc.log" >&2
                gate_fail "[$label] souc check missed error[${souc_expect}] on $entry (rc=$src_rc)"
            }
        fi
    fi
    cases=$((cases + 1))
}

# Positive P1 + epistemic surface controls
elab_case "p1_explicit_turbofish"       "typed num"   "skip" tests/sc_elaborate/p1_explicit_turbofish.sio
elab_case "p1_implicit_literal_infer"   "typed num"   "skip" tests/sc_elaborate/p1_implicit_literal_infer.sio
elab_case "p1_borrowed_bound_ok"        "typed num"   "ok"   tests/sc_elaborate/p1_borrowed_bound_ok.sio
elab_case "p1_qual_infer"               "typed num"   "skip" tests/sc_elaborate/p1_qual_infer_helper.sio tests/sc_elaborate/p1_qual_infer_main.sio
elab_case "p1_method_turbofish_ok"      "typed num"   "ok"   tests/sc_elaborate/p1_method_turbofish_ok.sio
elab_case "p1_nested_implicit_generic"  "typed num"   "skip" tests/sc_elaborate/p1_nested_implicit_generic_infer.sio
elab_case "p1_epistemic_precise_gate"   "typed num"   "skip" tests/sc_elaborate/p1_epistemic_precise_gate_ok.sio

# Negative E13 surface controls (Layer-(a) E315 coincidence with ./bin/souc check)
elab_case "n1_method_turbofish_bound"   "refused E315" "E315" tests/sc_elaborate/n1_method_turbofish_bound.sio
elab_case "n2_borrowed_bound"           "refused E315" "E315" tests/sc_elaborate/n2_borrowed_bound.sio
elab_case "n3_qual_bound"               "refused E315" "E315" tests/sc_elaborate/n3_qual_bound_helper.sio tests/sc_elaborate/n3_qual_bound_mid.sio tests/sc_elaborate/n3_qual_bound_main.sio
elab_case "n4_phantom_turbofish_bound"  "refused E315" "E315" tests/sc_elaborate/n4_phantom_turbofish_bound.sio
elab_case "n5_epistemic_unreleased"     "refused E314" "skip" tests/sc_elaborate/n5_epistemic_unreleased_knight.sio

# N4 unsolved phantom parameter obligation (elaborator refuses E315 before SCG)
elab_case "n4_unsolved_phantom_bound"   "elab_refused E315" "skip" tests/sc_elaborate/n4_unsolved_phantom_bound.sio

# Clinical Year-1 surface gates (end-to-end surface .sio -> sc_elaborate -> SCG -> N-way Core Lint)
elab_case "patient_a_clinical_gate"     "refused E314" "skip" demos/anniversary_year1/surface/patient_a_clinical_gate.sio
elab_case "patient_b_clinical_gate"     "typed num"    "skip" demos/anniversary_year1/surface/patient_b_clinical_gate.sio

require_min_count "$cases" 15 "elaborator cases"
engines_csv="$(IFS=,; echo "${ENGINES[*]}")"
echo "SC_SURFACE_ELABORATE_GATE_OK (${cases}/15 cases; engines=${engines_csv})"
