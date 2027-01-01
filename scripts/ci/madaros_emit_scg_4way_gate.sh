#!/usr/bin/env bash
# scripts/ci/madaros_emit_scg_4way_gate.sh
#
# Ousadia A (ADR-032 / ADR-033): Internal self-hosted Madaros `--emit-scg`
# bridge verified 4-way across independent Core Lint engines:
#   - Lean 4   (formal/.lake/build/bin/sc-core-check)
#   - OCaml    (tools/sc_lint_ml/)
#   - Sounio   (tools/sc_lint/sc_lint.sio)
#   - C++23    (tests/oracles/sc_generic/sc_lint_twin.cpp)
#
# Uses MADAROS_RAW_BIN (if set) or builds current-source Madaros via
# scripts/ci/build_modular_madaros.sh into a temp directory.
#
# Usage:
#   SC_LINT_REQUIRE_4WAY=1 bash scripts/ci/madaros_emit_scg_4way_gate.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

. "$ROOT/scripts/lib/gate_assert.sh"
. "$ROOT/scripts/lib/classify_compile.sh"
gate_name "madaros_emit_scg_4way_gate"

REQUIRE_3WAY="${SC_LINT_REQUIRE_3WAY:-0}"
REQUIRE_4WAY="${SC_LINT_REQUIRE_4WAY:-0}"
for arg in "$@"; do
    case "$arg" in
        --require-3way) REQUIRE_3WAY=1 ;;
        --require-4way) REQUIRE_4WAY=1; REQUIRE_3WAY=1 ;;
        -h|--help)
            sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) gate_fail "unknown argument: $arg" ;;
    esac
done

TMP="$(mktemp -d "${TMPDIR:-/tmp}/madaros-emit-scg-gate.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT

if [[ -n "${MADAROS_RAW_BIN:-}" && -x "${MADAROS_RAW_BIN:-}" ]]; then
    RAW_BIN="$MADAROS_RAW_BIN"
else
    RAW_BIN="$TMP/madaros_current"
    bash "$ROOT/scripts/ci/build_modular_madaros.sh" "$RAW_BIN" >"$TMP/madaros_build.log" 2>&1 || {
        tail -n 60 "$TMP/madaros_build.log" >&2 || true
        gate_fail "failed to build current-source Madaros"
    }
fi
require_executable "$RAW_BIN"

SIO_LINT="$TMP/sc_lint"
CPP_LINT="$TMP/sc_lint_twin"
./bin/souc compile tools/sc_lint/sc_lint.sio -o "$SIO_LINT" >"$TMP/lint_build.log" 2>&1 || {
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
if command -v dune >/dev/null 2>&1 && command -v ocamlc >/dev/null 2>&1; then
    mkdir -p "$TMP/ml_build"
    dune build --root "$ROOT/tools/sc_lint_ml" --build-dir "$TMP/ml_build" ./sc_lint_ml.exe >"$TMP/ml_build.log" 2>&1 || {
        cat "$TMP/ml_build.log" >&2
        gate_fail "failed to build tools/sc_lint_ml"
    }
    ML_BIN="$TMP/ml_build/default/sc_lint_ml.exe"
    require_executable "$ML_BIN"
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
    local label="$1" scg="$2" want="$3"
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
            echo "[$label] emitted SCG:" >&2
            cat "$scg" >&2
            gate_fail "[$label] engine=$eng got '$got' (want '$want')"
        fi
    done
}

cases=0
run_case() {
    local label="$1" src="$2" want_scg="$3" madaros_expect="$4"
    local scg="$TMP/${label}.scg"
    local log="$TMP/${label}.madaros.log"
    local rc=0

    if [[ "$madaros_expect" == "ok" ]]; then
        ( ulimit -S -s 524288 2>/dev/null || true; ulimit -v 67108864 2>/dev/null || true; exec timeout 120 "$RAW_BIN" --check "$src" --emit-scg "$scg" ) >"$log" 2>&1 || rc=$?
        if [[ "$rc" -ne 0 ]]; then
            cat "$log" >&2
            gate_fail "[$label] Madaros --check --emit-scg failed on positive fixture $src (rc=$rc)"
        fi
        grep -qF "check: OK" "$log" || { cat "$log" >&2; gate_fail "[$label] missing 'check: OK'"; }
    elif [[ "$madaros_expect" == "emit_only" ]]; then
        ( ulimit -S -s 524288 2>/dev/null || true; ulimit -v 67108864 2>/dev/null || true; exec timeout 120 "$RAW_BIN" --emit-scg "$src" "$scg" ) >"$log" 2>&1 || rc=$?
        if [[ "$rc" -ne 0 ]]; then
            cat "$log" >&2
            gate_fail "[$label] Madaros --emit-scg failed on $src (rc=$rc)"
        fi
    else
        # Expected compiler refusal: route through classify_compile.sh
        local tmp_rc=0
        sounio_capture_rc tmp_rc "$log" env bash -c 'ulimit -S -s 524288 2>/dev/null || true; ulimit -v 67108864 2>/dev/null || true; exec timeout 120 "$1" --check "$2" --emit-scg "$3"' _ "$RAW_BIN" "$src" "$scg"
        sounio_expect_refusal "$tmp_rc" "$log" "$label" || gate_fail "[$label] unexpected outcome on $src"
        grep -qF "error[${madaros_expect}]" "$log" || {
            cat "$log" >&2
            gate_fail "[$label] Madaros missed error[${madaros_expect}] on $src"
        }
    fi

    require_nonempty_file "$scg" "[$label] Madaros wrote empty or missing SCG"
    verify_scg_all "$label" "$scg" "$want_scg"
    # In-compiler embedded G1 SCG Core Lint (`--scg-lint`) must match all 4 engines.
    local inproc_got=""
    inproc_got="$("$RAW_BIN" --scg-lint "$scg" 2>"$TMP/${label}.inproc.err")" || {
        cat "$TMP/${label}.inproc.err" >&2 || true
        gate_fail "[$label] in-compiler --scg-lint failed on $scg"
    }
    if [[ "$inproc_got" != "$want_scg" ]]; then
        gate_fail "[$label] in-compiler --scg-lint got '$inproc_got' (want '$want_scg')"
    fi
    # In-process Madaros `--check-scg` (no intermediate file) on real .sio gates.
    if [[ "$madaros_expect" == "ok" ]]; then
        local cscg_log="$TMP/${label}.check_scg.log"
        ( ulimit -S -s 524288 2>/dev/null || true; ulimit -v 67108864 2>/dev/null || true; exec timeout 120 "$RAW_BIN" --check-scg "$src" ) >"$cscg_log" 2>&1 || {
            cat "$cscg_log" >&2
            gate_fail "[$label] in-compiler --check-scg failed on positive fixture $src"
        }
        grep -qF "scg-check: $want_scg" "$cscg_log" || { cat "$cscg_log" >&2; gate_fail "[$label] --check-scg missing 'scg-check: $want_scg'"; }
    elif [[ "$madaros_expect" != "emit_only" ]]; then
        local cscg_log="$TMP/${label}.check_scg.log" cscg_rc=0 want_code="${want_scg#refused }"
        sounio_capture_rc cscg_rc "$cscg_log" env bash -c 'ulimit -S -s 524288 2>/dev/null || true; ulimit -v 67108864 2>/dev/null || true; exec timeout 120 "$1" --check-scg "$2"' _ "$RAW_BIN" "$src"
        sounio_expect_refusal "$cscg_rc" "$cscg_log" "${label}_check_scg" || gate_fail "[$label] --check-scg unexpected outcome on $src"
        grep -qF "error[${want_code}]: SCG Core Lint refused" "$cscg_log" || { cat "$cscg_log" >&2; gate_fail "[$label] --check-scg missing 'error[${want_code}]: SCG Core Lint refused'"; }
    fi
    echo "  PASS [$label]: Madaros($madaros_expect) -> SCG -> ${#ENGINES[@]}-way+inproc == '$want_scg'"
    cases=$((cases + 1))
}

run_fail_closed() {
    local label="$1" src="$2"
    local scg="$TMP/${label}.scg"
    local log="$TMP/${label}.log"
    local tmp_rc=0
    sounio_capture_rc tmp_rc "$log" env bash -c 'ulimit -S -s 524288 2>/dev/null || true; ulimit -v 67108864 2>/dev/null || true; exec timeout 120 "$1" --emit-scg "$2" "$3"' _ "$RAW_BIN" "$src" "$scg"
    sounio_expect_refusal "$tmp_rc" "$log" "$label" || gate_fail "[$label] fail-closed check failed"
    if [[ -e "$scg" ]]; then
        gate_fail "[$label] fail-closed violation: wrote output file $scg"
    fi
    echo "  PASS [$label]: fail-closed refused (rc=$tmp_rc, no SCG written)"
    cases=$((cases + 1))
}

# Positive fixtures (real Madaros epistemic surface -> --emit-scg -> N-way SCG)
run_case "p01_a13_self_cancel"        "tests/madaros_emit_scg/p01_a13_self_cancel.sio"        "typed num" "ok"
run_case "p02_a13_scaled_cancel"      "tests/madaros_emit_scg/p02_a13_scaled_cancel.sio"      "typed num" "ok"
run_case "p03_a13_decimal_rationals"  "tests/madaros_emit_scg/p03_a13_decimal_rationals.sio"  "typed num" "ok"
run_case "p04_a13_zero_literal"       "tests/madaros_emit_scg/p04_a13_zero_literal.sio"       "typed num" "ok"
run_case "p05_aleatory_measure"       "tests/madaros_emit_scg/p05_aleatory_measure_precise.sio" "typed num" "ok"
run_case "p06_pair_field_projection"  "tests/madaros_emit_scg/p06_pair_field_projection.sio"  "typed num" "ok"
run_case "p07_generic_preserves_nok"  "tests/madaros_emit_scg/p07_generic_preserves_nok.sio"  "typed num" "emit_only"

# Negative fixtures (exact diagnostic coincidence: Madaros E314 == 4-way SCG refused E314)
run_case "n01_unreleased_knight"      "tests/madaros_emit_scg/n01_unreleased_knight_e314.sio"          "refused E314" "E314"
run_case "n02_author_no_cancel"       "tests/madaros_emit_scg/n02_author_occurrence_no_cancel_e314.sio" "refused E314" "E314"
run_case "n03_conflicting_bounds"     "tests/madaros_emit_scg/n03_conflicting_knight_bounds_e314.sio"  "refused E314" "E314"
run_case "n04_bilinear_knight"        "tests/madaros_emit_scg/n04_bilinear_knight_product_e314.sio"    "refused E314" "E314"
run_case "n05_decimal_near_miss"      "tests/madaros_emit_scg/n05_decimal_near_miss_e314.sio"          "refused E314" "E314"
run_case "n06_generic_bound_e315"     "tests/madaros_emit_scg/n06_generic_bound_violation_e315.sio"    "refused E315" "emit_only"

# Fail-closed unsupported construct
run_fail_closed "n07_unsupported_loop" "tests/madaros_emit_scg/n07_fail_closed_unsupported_loop.sio"

# Clinical Cleveland Clinic Cohort Gates (Ousadia C x Ousadia A)
run_case "cleveland_observed_gate"    "demos/cleveland_human_verdict/gates/observed_calibrator_gate.sio"    "typed num"    "ok"
run_case "cleveland_censored_gate"    "demos/cleveland_human_verdict/gates/censored_ca_unreleased_gate.sio" "refused E314" "E314"

# Multi-module closure + #3944 drop/trunc/requireExact surface (Step 3 expansion)
run_case "p08_multimodule_cancel"     "tests/madaros_emit_scg/p08_multimodule_main.sio"                 "typed num"                   "emit_only"
run_case "p09_drop_with_reason"       "tests/madaros_emit_scg/p09_drop_with_reason.sio"                 "typed D(\"bedside_display_only\")" "emit_only"
run_case "p10_require_exact_scalar"   "tests/madaros_emit_scg/p10_require_exact_pure_scalar.sio"        "typed num"                   "emit_only"
run_case "n08_require_exact_e230"     "tests/madaros_emit_scg/n08_require_exact_refuses_aleatory_e230.sio" "refused E230"             "emit_only"
run_case "n09_trunc_aleatory_e350"    "tests/madaros_emit_scg/n09_trunc_aleatory_refused_e350.sio"      "refused E350"                "emit_only"
run_case "n10_drop_missing_e351"      "tests/madaros_emit_scg/n10_drop_missing_reason_refused_e351.sio" "refused E351"                "emit_only"
run_case "n11_exact_after_drop_e352"  "tests/madaros_emit_scg/n11_require_exact_after_drop_refused_e352.sio" "refused E352"           "emit_only"
run_case "n12_multimodule_e314"       "tests/madaros_emit_scg/n12_multimodule_conflicting_knight_e314.sio"   "refused E314"           "emit_only"

# Clinical WDBC Oncology Multi-Module Gates (Study 303/404)
run_case "wdbc_fna_diff_release"      "demos/wdbc_human_verdict/gates/fna_differential_release_gate.sio"   "typed num"    "ok"
run_case "wdbc_fna_uncal_raw"         "demos/wdbc_human_verdict/gates/fna_uncalibrated_raw_gate.sio"       "refused E230" "E314"

# Clinical PhysioNet EEGMMIDB Neuro-EEG Multi-Module Gates (Study 505/606)
run_case "eeg_diff_ref"               "demos/eeg_octonion_verdict/gates/eeg_differential_referential_gate.sio"   "typed num"    "ok"
run_case "eeg_floating_gnd"           "demos/eeg_octonion_verdict/gates/eeg_floating_ground_unreleased_gate.sio" "refused E230" "E314"

# Clinical Billings Hospital Haberman Survival Multi-Module Gates (Study 707/808)
run_case "haberman_receptor_cal"      "demos/haberman_survival_verdict/gates/axillary_receptor_calibrated_gate.sio" "typed num"    "ok"
run_case "haberman_unmeasured_her2"   "demos/haberman_survival_verdict/gates/unmeasured_her2_era1958_gate.sio"      "refused E230" "E314"

# Clinical Kossakowski ESM Psychiatry & Motor-Imagery Gates (Study 909/1010 + R03/R04)
run_case "esm_taper_dose_cal"         "demos/esm_psychiatric_verdict/gates/esm_taper_dose_calibrated_gate.sio"      "typed num"    "ok"
run_case "esm_na_imputed_zero"        "demos/esm_psychiatric_verdict/gates/esm_na_imputed_zero_gate.sio"            "refused E230" "E314"
run_case "esm_scl90_timescale_clash"  "demos/esm_psychiatric_verdict/gates/esm_scl90_timescale_clash_gate.sio"      "refused E314" "E314"
run_case "eeg_motor_imagery_clash"    "demos/eeg_octonion_verdict/gates/eeg_motor_imagery_clash_gate.sio"           "refused E314" "E314"

# Cross-Lingual Semantic Networks (Studies 1111/1212) & Multi-Patient OpenESM (Studies 1313/1414)
run_case "sem_bilingual_anchor_cal"   "demos/cross_lingual_hyperbolic_verdict/gates/semantic_bilingual_anchor_calibrated_gate.sio" "typed num"    "ok"
run_case "sem_cross_corpus_clash"     "demos/cross_lingual_hyperbolic_verdict/gates/semantic_cross_corpus_weight_clash_gate.sio"   "refused E314" "E314"
run_case "openesm_within_subj_cal"    "demos/openesm_population_verdict/gates/openesm_within_subject_centered_gate.sio"            "typed num"    "ok"
run_case "openesm_excl_min_obs_imp"   "demos/openesm_population_verdict/gates/openesm_excluded_min_obs_imputed_gate.sio"           "refused E230" "E314"

# Year-2 Wave 2: FAERS/CYP3A4 DDI (Studies 1515/1616) & CHB-MIT Epilepsy (Studies 1717/1818)
run_case "cyp3a4_paired_trough_cal"   "demos/faers_cyp_ddi_verdict/gates/cyp3a4_paired_trough_calibrated_gate.sio"                 "typed num"    "ok"
run_case "cyp3a4_uncal_inhib_exact"   "demos/faers_cyp_ddi_verdict/gates/cyp3a4_uncalibrated_inhibitor_exact_gate.sio"             "refused E230" "E314"
run_case "chbmit_bipolar_cancel"      "demos/chbmit_epilepsy_verdict/gates/chbmit_bipolar_montage_cancel_gate.sio"                  "typed num"    "ok"
run_case "chbmit_clock_clash"         "demos/chbmit_epilepsy_verdict/gates/chbmit_cross_montage_clock_clash_gate.sio"              "refused E314" "E314"

# Year-2 Wave 3: All-30 Fano Orbits S_7/PSL(2,7) FAERS/DrugBank (Studies 1919/2020)
run_case "fano30_orbit_inv_cal"       "demos/faers_cyp_ddi_verdict/gates/fano30_orbit_invariant_calibrated_gate.sio"               "typed num"    "ok"
run_case "fano30_single_orbit_pick"   "demos/faers_cyp_ddi_verdict/gates/fano30_single_labelling_cherrypick_gate.sio"              "refused E314" "E314"

require_min_count "$cases" 44 "madaros_emit_scg cases"
engines_csv="$(IFS=,; echo "${ENGINES[*]}")"
echo "MADAROS_EMIT_SCG_4WAY_GATE_OK (${cases}/44 cases; engines=${engines_csv}+inproc)"
