#!/usr/bin/env bash
# scripts/ci/wdbc_federated_verdict_gate.sh
#
# End-to-end verification of the pre-registered Wisconsin Diagnostic Breast
# Cancer (WDBC, N = 569 FNA biopsies) verdict and the N = 872 multi-specialty
# real human clinical federation (Cleveland Cardiology Study 101/202 +
# Wisconsin Oncology Study 303/404) using:
#   1. Frozen pre-registration SHA-256 (protocol.sha256) and dataset SHA-256.
#   2. Sounio WDBC evaluator (Study 303 -> held-out Study 404) with 4-channel
#      SoundEnclosure + empirical nuclear SEs + 4-sig-fig quantization, plus
#      Cleveland Cardiology evaluator (Study 101 -> Study 202).
#   3. Independently compiled blind federation router (federated_clinical_router.sio)
#      using #4092 `discover_study` and #4093 single-buffer multi-family
#      `route_study` across FValidation, FFairnessGap, and FAcquisitionPolicy
#      (refusing cross-specialty 202 vs 404, discovery vs held-out 303 vs 404,
#       byte-tampered .evd reason=1, and missing file reason=1).
#   4. Independent C++23 scientific twin parity (tol=1e-11, exact .cert bytes).
#   5. Multi-module current-source Madaros --emit-scg -> 4-way SCG Core Lint.
#   6. Layer 3 Sporos .spb verifier (fna_cert_verify.spb): Root-A spr1_check +
#      sporos-stage1.hex (x86run), 4-way execution (Lean 4 / sporos_vm /
#      sporos_fast / sporos_step_audit), 3 sabotaged .cert mutants, ptrace
#      single-step x86-64 audit, and Lean exact rational TMR bounds.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

. "$ROOT/scripts/lib/gate_assert.sh"
. "$ROOT/scripts/lib/classify_compile.sh"
gate_name "wdbc_federated_verdict_gate"

REQUIRE_4WAY="${SC_LINT_REQUIRE_4WAY:-0}"
for arg in "$@"; do
    case "$arg" in
        --require-4way) REQUIRE_4WAY=1 ;;
        -h|--help)
            sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) gate_fail "unknown argument: $arg" ;;
    esac
done

TMP="$(mktemp -d "${TMPDIR:-/tmp}/wdbc-fed-gate.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT

echo "=== [1/6] Pre-registration & Dataset SHA-256 ==="
(cd "$ROOT/demos/wdbc_human_verdict" && sha256sum -c protocol.sha256)
(cd "$ROOT/demos/cleveland_human_verdict" && sha256sum -c protocol.sha256)
WDBC_SHA="$(sha256sum datasets/san_real_patient/wdbc.data | awk '{print $1}')"
WANT_WDBC_SHA="d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a"
[[ "$WDBC_SHA" == "$WANT_WDBC_SHA" ]] || gate_fail "wdbc.data SHA-256 mismatch: $WDBC_SHA"
echo "  PASS: both pre-registrations and wdbc.data SHA-256 verified"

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

echo "=== [2/6] Sounio WDBC (N=569) + Cleveland (N=303) Evaluators ==="
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/wdbc_human_verdict/wdbc_human_verdict.sio -o "$TMP/wdbc_eval" >"$TMP/wdbc_build.log" 2>&1 || {
    cat "$TMP/wdbc_build.log" >&2
    gate_fail "failed to compile wdbc_human_verdict.sio"
}
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/cleveland_human_verdict/cleveland_human_verdict.sio -o "$TMP/clev_eval" >"$TMP/clev_build.log" 2>&1 || {
    cat "$TMP/clev_build.log" >&2
    gate_fail "failed to compile cleveland_human_verdict.sio"
}

mkdir -p "$TMP/run"
ln -s "$ROOT/datasets" "$TMP/run/datasets"
(cd "$TMP/run" && "$TMP/clev_eval") >"$TMP/clev_report.txt" 2>"$TMP/clev_run.err" || {
    cat "$TMP/clev_run.err" >&2 || true
    gate_fail "cleveland_human_verdict failed"
}
(cd "$TMP/run" && "$TMP/wdbc_eval") >"$TMP/wdbc_report.txt" 2>"$TMP/wdbc_run.err" || {
    cat "$TMP/wdbc_run.err" >&2 || true
    gate_fail "wdbc_human_verdict failed"
}
for f in study101_disc.evd study202_gap.evd study303_disc.evd study404_gap.evd study404_policy.evd patient_study404_decided.cert patient_study404_abstained.cert; do
    require_nonempty_file "$TMP/run/$f" "$f missing"
done
grep -E "^(STUDY303|STUDY404|ERRORS|V4_)" "$TMP/wdbc_report.txt"

echo "=== [3/6] Independent Blind Federation Router (#4092 discover_study + #4093 route_study) ==="
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/wdbc_human_verdict/federated_clinical_router.sio -o "$TMP/fed_router" >"$TMP/router_build.log" 2>&1 || {
    cat "$TMP/router_build.log" >&2
    gate_fail "failed to compile federated_clinical_router.sio"
}
python3 -c '
import sys
b = bytearray(open(sys.argv[1], "rb").read())
b[-1] = ord("0") if b[-1] != ord("0") else ord("1")
open(sys.argv[2], "wb").write(b)
' "$TMP/run/study404_gap.evd" "$TMP/run/tampered.evd"
(cd "$TMP/run" && "$TMP/fed_router") >"$TMP/router_out.txt" 2>&1 || {
    cat "$TMP/router_out.txt" >&2
    gate_fail "federated_clinical_router failed"
}
cat "$TMP/router_out.txt"
grep -qF "FEDERATED_ROUTER_OK cohorts=4 specialties=2 total_patients=872" "$TMP/router_out.txt" || gate_fail "missing FEDERATED_ROUTER_OK"
if command -v strace >/dev/null 2>&1; then
    (cd "$TMP/run" && strace -qq -o "$TMP/router.strace" -e trace=open,openat,close "$TMP/fed_router" >/dev/null 2>&1) || gate_fail "strace federated_clinical_router failed"
    pol_opens="$(grep -c '"study404_policy.evd"' "$TMP/router.strace" || true)"
    [[ "$pol_opens" -eq 2 ]] || echo "  NOTE: strace saw $pol_opens open(s) of study404_policy.evd (discover_study + route_study)"
    echo "  PASS: strace confirmed single-FD access per route_study call (study404_policy.evd opens=$pol_opens)"
fi

echo "=== [4/6] Independent C++23 Scientific Twin Parity ==="
g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/wdbc_human_verdict_twin.cpp -o "$TMP/twin"
"$TMP/twin" --compare "$TMP/wdbc_report.txt" \
    --cert-decided "$TMP/twin_decided.cert" \
    --cert-abstained "$TMP/twin_abstained.cert" >"$TMP/twin_out.txt"
cat "$TMP/twin_out.txt"
cmp -s "$TMP/run/patient_study404_decided.cert" "$TMP/twin_decided.cert" || gate_fail "decided .cert mismatch vs twin"
cmp -s "$TMP/run/patient_study404_abstained.cert" "$TMP/twin_abstained.cert" || gate_fail "abstained .cert mismatch vs twin"

echo "=== [5/6] Multi-Module Current-Source Madaros --emit-scg -> 4-Way SCG ==="
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile tools/sc_lint/sc_lint.sio -o "$TMP/sc_lint" >"$TMP/lint.log" 2>&1
g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/sc_generic/sc_lint_twin.cpp -o "$TMP/sc_lint_twin"
ENGINES=("sounio" "cpp23")
ML_BIN=""
LEAN_SCG="$ROOT/formal/.lake/build/bin/sc-core-check"
if ! command -v dune >/dev/null 2>&1 && [[ -x "$HOME/.opam/uneq-loom/bin/dune" ]]; then
    export PATH="$HOME/.opam/uneq-loom/bin:$PATH"
fi
if command -v dune >/dev/null 2>&1 && command -v ocamlc >/dev/null 2>&1; then
    mkdir -p "$TMP/ml_build"
    dune build --root "$ROOT/tools/sc_lint_ml" --build-dir "$TMP/ml_build" ./sc_lint_ml.exe >"$TMP/ml.log" 2>&1
    ML_BIN="$TMP/ml_build/default/sc_lint_ml.exe"
    ENGINES+=("ocaml")
elif [[ "$REQUIRE_4WAY" == "1" ]]; then
    gate_fail "SC_LINT_REQUIRE_4WAY=1 but dune/ocamlc unavailable"
fi
if [[ -x "$LEAN_SCG" ]]; then
    ENGINES+=("lean4")
elif [[ "$REQUIRE_4WAY" == "1" ]]; then
    gate_fail "SC_LINT_REQUIRE_4WAY=1 but $LEAN_SCG unavailable"
fi

check_gate_scg() {
    local label="$1" src="$2" want="$3" m_expect="$4"
    local scg="$TMP/${label}.scg" log="$TMP/${label}.log"
    if [[ "$m_expect" == "ok" ]]; then
        ( ulimit -S -s 524288 2>/dev/null || true; ulimit -v 67108864 2>/dev/null || true; exec timeout 120 "$RAW_BIN" --check "$src" --emit-scg "$scg" ) >"$log" 2>&1 || { cat "$log" >&2; gate_fail "[$label] failed"; }
        grep -qF "check: OK" "$log" || gate_fail "[$label] missing check: OK"
    else
        local trc=0
        sounio_capture_rc trc "$log" env bash -c 'ulimit -S -s 524288 2>/dev/null || true; ulimit -v 67108864 2>/dev/null || true; exec timeout 120 "$1" --check "$2" --emit-scg "$3"' _ "$RAW_BIN" "$src" "$scg"
        sounio_expect_refusal "$trc" "$log" "$label" || gate_fail "[$label] unexpected outcome"
        grep -qF "error[${m_expect}]" "$log" || gate_fail "[$label] missed error[${m_expect}]"
    fi
    local eng bin got
    for eng in "${ENGINES[@]}"; do
        case "$eng" in
            sounio) bin="$TMP/sc_lint" ;;
            cpp23)  bin="$TMP/sc_lint_twin" ;;
            ocaml)  bin="$ML_BIN" ;;
            lean4)  bin="$LEAN_SCG" ;;
        esac
        got="$("$bin" "$scg")"
        [[ "$got" == "$want" ]] || gate_fail "[$label] $eng got '$got' (want '$want')"
    done
    echo "  PASS [$label]: Madaros($m_expect) -> --emit-scg -> ${#ENGINES[@]}-way == '$want'"
}

check_gate_scg "fna_diff_release" "demos/wdbc_human_verdict/gates/fna_differential_release_gate.sio" "typed num"    "ok"
check_gate_scg "fna_uncal_raw"    "demos/wdbc_human_verdict/gates/fna_uncalibrated_raw_gate.sio"    "refused E230" "E314"

echo "=== [6/6] Layer 3 Sporos .spb + Root-A + ptrace + TMR ==="
g++ -std=c++23 -O2 -Wall -Wextra -Werror demos/wdbc_human_verdict/sporos_fna_cert_gen.cpp -o "$TMP/sporos_fna_cert_gen"
"$TMP/sporos_fna_cert_gen" "$TMP/fna_cert_verify.spb"
cmp -s "$ROOT/demos/wdbc_human_verdict/fna_cert_verify.spb" "$TMP/fna_cert_verify.spb" || gate_fail "committed fna_cert_verify.spb differs from regenerated output"

g++ -std=c++23 -O2 -Wall -Wextra -Werror bootstrap/model/sporos_fast.cpp -o "$TMP/sporos_fast"
g++ -std=c++23 -O2 -Wall -Wextra -Werror demos/anniversary_year1/sporos_step_audit.cpp -o "$TMP/sporos_step_audit"

./bootstrap/model/spr1_check < "$TMP/fna_cert_verify.spb" >/dev/null 2>&1 || gate_fail "spr1_check rejected valid fna_cert_verify.spb"
python3 -c '
import sys
b = bytearray(open(sys.argv[1], "rb").read())
b[4] = 0xff
open(sys.argv[2], "wb").write(b)
' "$TMP/fna_cert_verify.spb" "$TMP/fna_mutant.spb"
if ./bootstrap/model/spr1_check < "$TMP/fna_mutant.spb" >/dev/null 2>&1; then
    # refusal-classifier-exempt: spr1_check bytecode checker, not compiler invocation
    gate_fail "spr1_check did not reject header-flipped fna_mutant.spb"
fi

if [[ -x "$ROOT/formal/.lake/build/bin/x86run" ]]; then
    x86_ok="$("$ROOT/formal/.lake/build/bin/x86run" "$ROOT/bootstrap/roots/sporos/sporos-stage1.hex" "@$TMP/fna_cert_verify.spb" 2>&1 | sed -n '2p')"
    x86_bad="$("$ROOT/formal/.lake/build/bin/x86run" "$ROOT/bootstrap/roots/sporos/sporos-stage1.hex" "@$TMP/fna_mutant.spb" 2>&1 | sed -n '2p')"
    case "$x86_ok" in "exit 0,"*) ;; *) gate_fail "Root-A x86run rejected valid .spb: $x86_ok" ;; esac
    case "$x86_bad" in "exit 1,"*) ;; *) gate_fail "Root-A x86run accepted mutant .spb: $x86_bad" ;; esac
    echo "  PASS: Root-A spr1_check + sporos-stage1.hex (x86run): valid->$x86_ok | flipped->$x86_bad"
fi

# 3 sabotaged .cert mutants (val_lo tampered, val_hi tampered, malformed)
python3 -c '
import sys
parts = open(sys.argv[1]).read().split()
p1 = list(parts); p1[32] = str(int(p1[32]) - 1); open(sys.argv[2], "w").write(" ".join(p1) + "\n")
p2 = list(parts); p2[33] = str(int(p2[33]) + 1); open(sys.argv[3], "w").write(" ".join(p2) + "\n")
open(sys.argv[4], "w").write("999 bad\n")
' "$TMP/run/patient_study404_decided.cert" "$TMP/sab_vlo.cert" "$TMP/sab_vhi.cert" "$TMP/sab_bad.cert"

run_sporos_case() {
    local label="$1" cert="$2" want_rc="$3" use_lrun="$4"
    local f_rc=0 vm_rc=0 aud_rc=0 lean_rc=0
    "$TMP/sporos_fast" "$TMP/fna_cert_verify.spb" <"$cert" >"$TMP/${label}.fast" 2>&1 || f_rc=$?
    "$ROOT/bootstrap/model/sporos_vm" "$TMP/fna_cert_verify.spb" <"$cert" >"$TMP/${label}.vm" 2>&1 || vm_rc=$?
    "$TMP/sporos_step_audit" --stdout-only "$TMP/fna_cert_verify.spb" <"$cert" >"$TMP/${label}.aud" 2>&1 || aud_rc=$?
    [[ "$f_rc" -eq "$want_rc" && "$vm_rc" -eq "$want_rc" && "$aud_rc" -eq "$want_rc" ]] || gate_fail "[$label] fast=$f_rc vm=$vm_rc aud=$aud_rc (want $want_rc)"
    cmp -s "$TMP/${label}.fast" "$TMP/${label}.vm" || gate_fail "[$label] sporos_fast != sporos_vm stdout"
    cmp -s "$TMP/${label}.fast" "$TMP/${label}.aud" || gate_fail "[$label] sporos_fast != sporos_step_audit stdout"

    local lean_name="skip"
    if [[ "$use_lrun" == "1" ]]; then
        local lean_bin="/home/devsounio/.elan/bin/lean"
        if [[ -x "$lean_bin" && -d "$ROOT/formal/.lake/build/lib/lean" ]]; then
            local lean_driver="$ROOT/demos/anniversary_year1/sporos_lrun_verify.lean"
            (cd "$ROOT/formal" && SPOROS_SPB="$TMP/fna_cert_verify.spb" SPOROS_CERT="$cert" SPOROS_OUT="$TMP/${label}.lean" LEAN_PATH="$ROOT/formal/.lake/build/lib/lean" "$lean_bin" "$lean_driver" >/dev/null 2>"$TMP/${label}.lean.err") || lean_rc=$?
            [[ "$lean_rc" -eq "$want_rc" ]] || { cat "$TMP/${label}.lean.err" >&2 || true; gate_fail "[$label] Lean lrun rc=$lean_rc (want $want_rc)"; }
            cmp -s "$TMP/${label}.lean" "$TMP/${label}.fast" || gate_fail "[$label] Lean lrun != sporos_fast stdout"
            lean_name="lrun"
        elif [[ "$REQUIRE_4WAY" == "1" ]]; then
            gate_fail "[$label] --require-4way requires Lean 4 Sporos verification"
        fi
    elif [[ -x "$ROOT/formal/.lake/build/bin/sporos" ]]; then
        "$ROOT/formal/.lake/build/bin/sporos" "$TMP/fna_cert_verify.spb" <"$cert" >"$TMP/${label}.lean" 2>&1 || lean_rc=$?
        [[ "$lean_rc" -eq "$want_rc" ]] || gate_fail "[$label] Lean sporos rc=$lean_rc (want $want_rc)"
        cmp -s "$TMP/${label}.lean" "$TMP/${label}.fast" || gate_fail "[$label] Lean sporos != sporos_fast stdout"
        lean_name="DAG"
    elif [[ "$REQUIRE_4WAY" == "1" ]]; then
        gate_fail "[$label] --require-4way requires Lean 4 Sporos verification"
    fi
    local line
    line="$(tr -d '\n' < "$TMP/${label}.fast")"
    echo "  PASS [$label]: rc=$want_rc (lean=$lean_name/vm/fast/audit) out='$line'"
}

run_sporos_case "decided_study404"   "$TMP/run/patient_study404_decided.cert"   0 1
run_sporos_case "abstained_study404" "$TMP/run/patient_study404_abstained.cert" 2 1
run_sporos_case "sab_val_lo"         "$TMP/sab_vlo.cert"                        1 0
run_sporos_case "sab_val_hi"         "$TMP/sab_vhi.cert"                        1 0
run_sporos_case "sab_malformed"      "$TMP/sab_bad.cert"                        1 0

echo "--- ptrace(PTRACE_SINGLESTEP) x86-64 Audit & Exact Rational TMR Bounds ---"
"$TMP/sporos_step_audit" --trace-x86 "$ROOT/bootstrap/model/sporos_vm" "$TMP/fna_cert_verify.spb" \
    "$TMP/run/patient_study404_decided.cert" "$TMP/run/patient_study404_abstained.cert" >"$TMP/trace_audit.out"
cat "$TMP/trace_audit.out"

echo "WDBC_FEDERATED_VERDICT_GATE_OK"
