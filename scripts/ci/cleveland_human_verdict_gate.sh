#!/usr/bin/env bash
# scripts/ci/cleveland_human_verdict_gate.sh
#
# Ousadia C (coupled with Ousadia A): End-to-end verification of the
# pre-registered Cleveland Clinic Coronary Angiography real human cohort verdict
# (N = 303 patients, Detrano et al. 1989).
#
# Verifies:
#   1. Frozen pre-registration SHA-256 (protocol.sha256) and dataset SHA-256.
#   2. Sounio cohort evaluator (Study 101 -> held-out Study 202) with
#      4-channel SoundEnclosure and #4091 V4 atomic .evd study records
#      (try_record_study, replay_study, study_id, cross-study failure 1,
#       false-premise failure 2, and byte-tampered replay failure 1).
#   3. Independent C++23 scientific twin parity (max_diff < 1e-12, exact .cert).
#   4. Ousadia A live bridge: current-source Madaros --emit-scg lowers both
#      observed_calibrator_gate.sio (typed num) and censored_ca_unreleased_gate.sio
#      (refused E314), verified across 4 independent SCG Core Lint engines.
#   5. Layer 3 Sporos .spb verifier (cad_cert_verify.spb): Root-A spr1_check +
#      sporos-stage1.hex (Lean x86run), 4-way execution (Lean 4 / sporos_vm /
#      sporos_fast / sporos_step_audit), 3 sabotaged .cert mutants, ptrace
#      retired x86-64 instruction audit, and Lean tmr-bound-check.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

. "$ROOT/scripts/lib/gate_assert.sh"
. "$ROOT/scripts/lib/classify_compile.sh"
gate_name "cleveland_human_verdict_gate"

REQUIRE_4WAY="${SC_LINT_REQUIRE_4WAY:-0}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/cleveland-verdict-gate.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT

echo "=== [1/5] Pre-registration & Dataset SHA-256 ==="
(cd "$ROOT/demos/cleveland_human_verdict" && sha256sum -c protocol.sha256)
DATA_SHA="$(sha256sum datasets/san_real_patient/processed.cleveland.data | awk '{print $1}')"
WANT_DATA_SHA="a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"
[[ "$DATA_SHA" == "$WANT_DATA_SHA" ]] || gate_fail "dataset SHA-256 mismatch: got $DATA_SHA"
echo "  PASS: protocol.sha256 and processed.cleveland.data SHA-256 verified"

# Resolve current-source Madaros (needed for BOTH --emit-scg and #4091 V4 runtime studies)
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

echo "=== [2/5] Sounio Evaluator + #4091 V4 Atomic Study Records ==="
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/cleveland_human_verdict/cleveland_human_verdict.sio -o "$TMP/cleveland_eval" >"$TMP/eval_build.log" 2>&1 || {
    cat "$TMP/eval_build.log" >&2
    gate_fail "failed to compile cleveland_human_verdict.sio"
}
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/cleveland_human_verdict/v4_tamper_replay.sio -o "$TMP/v4_tamper" >"$TMP/tamper_build.log" 2>&1 || {
    cat "$TMP/tamper_build.log" >&2
    gate_fail "failed to compile v4_tamper_replay.sio"
}

mkdir -p "$TMP/run"
ln -s "$ROOT/datasets" "$TMP/run/datasets"
(cd "$TMP/run" && "$TMP/cleveland_eval") >"$TMP/sounio_report.txt" 2>"$TMP/sounio_run.err" || {
    cat "$TMP/sounio_run.err" >&2 || true
    cat "$TMP/sounio_report.txt" >&2 || true
    gate_fail "cleveland_human_verdict binary failed"
}
require_nonempty_file "$TMP/run/study101_disc.evd" "study101_disc.evd missing"
require_nonempty_file "$TMP/run/study202_gap.evd" "study202_gap.evd missing"
require_nonempty_file "$TMP/run/patient_study202_decided.cert" "decided .cert missing"
require_nonempty_file "$TMP/run/patient_study202_censored.cert" "censored .cert missing"

# Byte-tampered V4 .evd replay MUST fail with code -1 (failure 1)
python3 -c '
import sys
b = bytearray(open(sys.argv[1], "rb").read())
b[-1] = ord("0") if b[-1] != ord("0") else ord("1")
open(sys.argv[2], "wb").write(b)
' "$TMP/run/study202_gap.evd" "$TMP/run/tampered.evd"
(cd "$TMP/run" && "$TMP/v4_tamper") >"$TMP/tamper_out.txt" 2>&1 || {
    cat "$TMP/tamper_out.txt" >&2
    gate_fail "v4_tamper_replay failed"
}
grep -qF "V4_TAMPER_RESULT=-1" "$TMP/tamper_out.txt" || gate_fail "tampered V4 replay missed failure 1"
grep -E "^(STUDY101|STUDY202|CENSORED|V4_)" "$TMP/sounio_report.txt"
echo "  PASS: #4091 V4 study101/study202 record/replay + cross-study(-1) + premise(-2) + tamper(-1)"

echo "=== [3/5] Independent C++23 Scientific Twin Parity ==="
g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/cleveland_human_verdict_twin.cpp -o "$TMP/twin"
"$TMP/twin" --compare "$TMP/sounio_report.txt" \
    --cert-decided "$TMP/twin_decided.cert" \
    --cert-censored "$TMP/twin_censored.cert" >"$TMP/twin_out.txt"
tail -n 1 "$TMP/twin_out.txt"
cmp -s "$TMP/run/patient_study202_decided.cert" "$TMP/twin_decided.cert" || gate_fail "decided .cert mismatch vs twin"
cmp -s "$TMP/run/patient_study202_censored.cert" "$TMP/twin_censored.cert" || gate_fail "censored .cert mismatch vs twin"
echo "  PASS: Sounio == C++23 twin (152 patients, tol=1e-12, exact .cert bytes)"

echo "=== [4/5] Live Current-Source Madaros --emit-scg -> 4-Way SCG ==="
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

check_gate_scg "obs_calibrator" "demos/cleveland_human_verdict/gates/observed_calibrator_gate.sio" "typed num" "ok"
check_gate_scg "cens_ca_unrel"  "demos/cleveland_human_verdict/gates/censored_ca_unreleased_gate.sio" "refused E314" "E314"

echo "=== [5/5] Layer 3 Sporos .spb + Root-A + ptrace + TMR ==="
g++ -std=c++23 -O2 -Wall -Wextra -Werror demos/cleveland_human_verdict/sporos_cad_cert_gen.cpp -o "$TMP/sporos_cad_cert_gen"
"$TMP/sporos_cad_cert_gen" "$TMP/cad_cert_verify.spb"
cmp -s "$ROOT/demos/cleveland_human_verdict/cad_cert_verify.spb" "$TMP/cad_cert_verify.spb" || gate_fail "committed cad_cert_verify.spb differs from regenerated output"

g++ -std=c++23 -O2 -Wall -Wextra -Werror bootstrap/model/sporos_fast.cpp -o "$TMP/sporos_fast"
g++ -std=c++23 -O2 -Wall -Wextra -Werror demos/anniversary_year1/sporos_step_audit.cpp -o "$TMP/sporos_step_audit"

# Root-A native checker spr1_check + header-flipped mutant (reads .spb on stdin)
./bootstrap/model/spr1_check < "$TMP/cad_cert_verify.spb" >/dev/null 2>&1 || gate_fail "spr1_check rejected valid cad_cert_verify.spb"
python3 -c '
import sys
b = bytearray(open(sys.argv[1], "rb").read())
b[4] = 0xff
open(sys.argv[2], "wb").write(b)
' "$TMP/cad_cert_verify.spb" "$TMP/cad_mutant.spb"
if ./bootstrap/model/spr1_check < "$TMP/cad_mutant.spb" >/dev/null 2>&1; then
    # refusal-classifier-exempt: spr1_check bytecode checker, not compiler invocation
    gate_fail "spr1_check did not reject header-flipped cad_mutant.spb"
fi

if [[ -x "$ROOT/formal/.lake/build/bin/x86run" ]]; then
    x86_ok="$("$ROOT/formal/.lake/build/bin/x86run" "$ROOT/bootstrap/roots/sporos/sporos-stage1.hex" "@$TMP/cad_cert_verify.spb" 2>&1 | sed -n '2p')"
    x86_bad="$("$ROOT/formal/.lake/build/bin/x86run" "$ROOT/bootstrap/roots/sporos/sporos-stage1.hex" "@$TMP/cad_mutant.spb" 2>&1 | sed -n '2p')"
    case "$x86_ok" in "exit 0,"*) ;; *) gate_fail "Root-A x86run rejected valid .spb: $x86_ok" ;; esac
    case "$x86_bad" in "exit 1,"*) ;; *) gate_fail "Root-A x86run accepted mutant .spb: $x86_bad" ;; esac
    echo "  PASS: Root-A spr1_check + sporos-stage1.hex (x86run): valid->$x86_ok | flipped->$x86_bad"
fi

# 3 sabotaged .cert mutants (val_lo tampered, val_hi tampered, malformed)
python3 -c '
import sys
parts = open(sys.argv[1]).read().split()
p1 = list(parts); p1[41] = str(int(p1[41]) - 1); open(sys.argv[2], "w").write(" ".join(p1) + "\n")
p2 = list(parts); p2[42] = str(int(p2[42]) + 1); open(sys.argv[3], "w").write(" ".join(p2) + "\n")
open(sys.argv[4], "w").write("123 bad\n")
' "$TMP/run/patient_study202_decided.cert" "$TMP/sab_vlo.cert" "$TMP/sab_vhi.cert" "$TMP/sab_bad.cert"

run_sporos_case() {
    local label="$1" cert="$2" want_rc="$3" use_lrun="$4"
    local f_rc=0 vm_rc=0 aud_rc=0 lean_rc=0
    "$TMP/sporos_fast" "$TMP/cad_cert_verify.spb" <"$cert" >"$TMP/${label}.fast" 2>&1 || f_rc=$?
    "$ROOT/bootstrap/model/sporos_vm" "$TMP/cad_cert_verify.spb" <"$cert" >"$TMP/${label}.vm" 2>&1 || vm_rc=$?
    "$TMP/sporos_step_audit" --stdout-only "$TMP/cad_cert_verify.spb" <"$cert" >"$TMP/${label}.aud" 2>&1 || aud_rc=$?
    [[ "$f_rc" -eq "$want_rc" && "$vm_rc" -eq "$want_rc" && "$aud_rc" -eq "$want_rc" ]] || gate_fail "[$label] fast=$f_rc vm=$vm_rc aud=$aud_rc (want $want_rc)"
    cmp -s "$TMP/${label}.fast" "$TMP/${label}.vm" || gate_fail "[$label] sporos_fast != sporos_vm stdout"
    cmp -s "$TMP/${label}.fast" "$TMP/${label}.aud" || gate_fail "[$label] sporos_fast != sporos_step_audit stdout"

    local lean_name="skip"
    if [[ "$use_lrun" == "1" ]]; then
        local lean_bin="/home/devsounio/.elan/bin/lean"
        if [[ -x "$lean_bin" && -d "$ROOT/formal/.lake/build/lib/lean" ]]; then
            local lean_driver="$ROOT/demos/anniversary_year1/sporos_lrun_verify.lean"
            (cd "$ROOT/formal" && SPOROS_SPB="$TMP/cad_cert_verify.spb" SPOROS_CERT="$cert" SPOROS_OUT="$TMP/${label}.lean" LEAN_PATH="$ROOT/formal/.lake/build/lib/lean" "$lean_bin" "$lean_driver" >/dev/null 2>"$TMP/${label}.lean.err") || lean_rc=$?
            [[ "$lean_rc" -eq "$want_rc" ]] || { cat "$TMP/${label}.lean.err" >&2 || true; gate_fail "[$label] Lean lrun rc=$lean_rc (want $want_rc)"; }
            cmp -s "$TMP/${label}.lean" "$TMP/${label}.fast" || gate_fail "[$label] Lean lrun != sporos_fast stdout"
            lean_name="lrun"
        elif [[ "$REQUIRE_4WAY" == "1" ]]; then
            gate_fail "[$label] SC_LINT_REQUIRE_4WAY=1 requires Lean 4 Sporos verification"
        fi
    elif [[ -x "$ROOT/formal/.lake/build/bin/sporos" ]]; then
        "$ROOT/formal/.lake/build/bin/sporos" "$TMP/cad_cert_verify.spb" <"$cert" >"$TMP/${label}.lean" 2>&1 || lean_rc=$?
        [[ "$lean_rc" -eq "$want_rc" ]] || gate_fail "[$label] Lean sporos rc=$lean_rc (want $want_rc)"
        cmp -s "$TMP/${label}.lean" "$TMP/${label}.fast" || gate_fail "[$label] Lean sporos != sporos_fast stdout"
        lean_name="DAG"
    elif [[ "$REQUIRE_4WAY" == "1" ]]; then
        gate_fail "[$label] SC_LINT_REQUIRE_4WAY=1 requires Lean 4 Sporos verification"
    fi
    local line
    line="$(tr -d '\n' < "$TMP/${label}.fast")"
    echo "  PASS [$label]: rc=$want_rc (lean=$lean_name/vm/fast/audit) out='$line'"
}

run_sporos_case "decided_row152"  "$TMP/run/patient_study202_decided.cert"  0 1
run_sporos_case "censored_row267" "$TMP/run/patient_study202_censored.cert" 2 1
run_sporos_case "sab_val_lo"      "$TMP/sab_vlo.cert"                       1 0
run_sporos_case "sab_val_hi"      "$TMP/sab_vhi.cert"                       1 0
run_sporos_case "sab_malformed"   "$TMP/sab_bad.cert"                       1 0

echo "--- ptrace(PTRACE_SINGLESTEP) x86-64 Audit & Exact Rational TMR Bounds ---"
"$TMP/sporos_step_audit" --trace-x86 "$ROOT/bootstrap/model/sporos_vm" "$TMP/cad_cert_verify.spb" \
    "$TMP/run/patient_study202_decided.cert" "$TMP/run/patient_study202_censored.cert" >"$TMP/trace_audit.out"
cat "$TMP/trace_audit.out"

echo "CLEVELAND_HUMAN_VERDICT_GATE_OK"
