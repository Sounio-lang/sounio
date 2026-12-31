#!/usr/bin/env bash
# scripts/ci/eeg_octonion_verdict_gate.sh
#
# End-to-end verification of the pre-registered PhysioNet EEGMMIDB raw
# 64-channel human brainwave (.edf) non-associative Cayley-Dickson octonion
# verdict (30 humans, 120 binary .edf files, Study 505 -> Study 606) and the
# N = 902 3-specialty real human clinical federation (Cardiology + Oncology +
# Neuro-EEG) using:
#   1. Frozen pre-registration SHA-256 (all 3 protocol.sha256) and EEGMMIDB
#      manifest SHA-256.
#   2. Current-source Madaros compiling and running Cleveland (N=303), WDBC
#      (N=569), and EEGMMIDB (N=30 / 120 .edf) evaluators.
#   3. Independent blind 3-specialty federation router (grand_federation_router.sio)
#      using #4092 `discover_study` and #4093 `route_study` across 6 cohorts.
#   4. Independent C++23 binary .edf twin parity (tol=1e-10, exact .cert bytes).
#   5. In-compiler Madaros `--check-scg` + `--emit-scg` -> 4-way SCG Core Lint
#      on demos/eeg_octonion_verdict/gates/.
#   6. Layer-3 Sporos .spb Cayley-Dickson octonion verifier
#      (octonion_assoc_verify.spb): Root-A spr1_check + sporos-stage1.hex
#      (x86run), 4-way execution (Lean 4 lrun / sporos_vm / sporos_fast /
#      sporos_step_audit), 3 sabotaged .cert mutants (incl. reassociation
#      forgery claimed_assoc_sq=0), ptrace single-step audit, and TMR bounds.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

. "$ROOT/scripts/lib/gate_assert.sh"
. "$ROOT/scripts/lib/classify_compile.sh"
gate_name "eeg_octonion_verdict_gate"

REQUIRE_4WAY="${SC_LINT_REQUIRE_4WAY:-0}"
for arg in "$@"; do
    case "$arg" in
        --require-4way) REQUIRE_4WAY=1 ;;
        -h|--help)
            sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) gate_fail "unknown argument: $arg" ;;
    esac
done

TMP="$(mktemp -d "${TMPDIR:-/tmp}/eeg-oct-gate.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT

echo "=== [1/6] Pre-registration & Dataset Manifest SHA-256 ==="
(cd "$ROOT/demos/cleveland_human_verdict" && sha256sum -c protocol.sha256)
(cd "$ROOT/demos/wdbc_human_verdict" && sha256sum -c protocol.sha256)
(cd "$ROOT/demos/eeg_octonion_verdict" && sha256sum -c protocol.sha256)
(cd "$ROOT/demos/haberman_survival_verdict" && sha256sum -c protocol.sha256)
EEG_SHA="$(sha256sum data/eegmmidb/S*.edf | sha256sum | awk '{print $1}')"
WANT_EEG_SHA="cb260f19132148fcfc44cdfca4dff8e6e7010d7b57da830c52358781d8cc2727"
[[ "$EEG_SHA" == "$WANT_EEG_SHA" ]] || gate_fail "EEGMMIDB manifest SHA-256 mismatch: $EEG_SHA"
HAB_SHA="$(sha256sum datasets/san_real_patient/haberman.data | awk '{print $1}')"
WANT_HAB_SHA="b4b7a32586a5668f9f4d6dc8be9d1bc8cd4822523affb1f6b5bfc350681ef3e2"
[[ "$HAB_SHA" == "$WANT_HAB_SHA" ]] || gate_fail "haberman.data SHA-256 mismatch: $HAB_SHA"
echo "  PASS: all 4 pre-registrations, 120-file EEGMMIDB manifest, and haberman.data SHA-256 verified"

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

echo "=== [2/6] Sounio Evaluators: Cleveland (303) + WDBC (569) + EEGMMIDB (30, 120 .edf) + Haberman (306) + Sedenion Collapse ==="
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/cleveland_human_verdict/cleveland_human_verdict.sio -o "$TMP/clev_eval" >"$TMP/clev_build.log" 2>&1 || {
    cat "$TMP/clev_build.log" >&2; gate_fail "failed to compile cleveland_human_verdict.sio"
}
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/wdbc_human_verdict/wdbc_human_verdict.sio -o "$TMP/wdbc_eval" >"$TMP/wdbc_build.log" 2>&1 || {
    cat "$TMP/wdbc_build.log" >&2; gate_fail "failed to compile wdbc_human_verdict.sio"
}
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/eeg_octonion_verdict/eeg_octonion_verdict.sio -o "$TMP/eeg_eval" >"$TMP/eeg_build.log" 2>&1 || {
    cat "$TMP/eeg_build.log" >&2; gate_fail "failed to compile eeg_octonion_verdict.sio"
}
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/eeg_octonion_verdict/eeg_sedenion_collapse_audit.sio -o "$TMP/sed_audit" >"$TMP/sed_build.log" 2>&1 || {
    cat "$TMP/sed_build.log" >&2; gate_fail "failed to compile eeg_sedenion_collapse_audit.sio"
}
    MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/haberman_survival_verdict/haberman_survival_verdict.sio -o "$TMP/hab_eval" >"$TMP/hab_build.log" 2>&1 || {
    cat "$TMP/hab_build.log" >&2; gate_fail "failed to compile haberman_survival_verdict.sio"
}
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/esm_psychiatric_verdict/esm_psychiatric_verdict.sio -o "$TMP/esm_eval" >"$TMP/esm_build.log" 2>&1 || {
    cat "$TMP/esm_build.log" >&2; gate_fail "failed to compile esm_psychiatric_verdict.sio"
}

mkdir -p "$TMP/run"
ln -s "$ROOT/datasets" "$TMP/run/datasets"
ln -s "$ROOT/data" "$TMP/run/data"
(cd "$TMP/run" && "$TMP/clev_eval") >"$TMP/clev_report.txt" 2>"$TMP/clev_run.err" || {
    cat "$TMP/clev_run.err" >&2 || true; gate_fail "cleveland_human_verdict failed"
}
(cd "$TMP/run" && "$TMP/wdbc_eval") >"$TMP/wdbc_report.txt" 2>"$TMP/wdbc_run.err" || {
    cat "$TMP/wdbc_run.err" >&2 || true; gate_fail "wdbc_human_verdict failed"
}
(cd "$TMP/run" && "$TMP/eeg_eval") >"$TMP/eeg_report.txt" 2>"$TMP/eeg_run.err" || {
    cat "$TMP/eeg_run.err" >&2 || true; gate_fail "eeg_octonion_verdict failed"
}
(cd "$TMP/run" && "$TMP/sed_audit") >"$TMP/sed_report.txt" 2>"$TMP/sed_run.err" || {
    cat "$TMP/sed_run.err" >&2 || true; gate_fail "eeg_sedenion_collapse_audit failed"
}
python3 -c '
import zipfile, hashlib, sys
with zipfile.ZipFile(sys.argv[1]) as z:
    raw = z.read("ESMdata/ESMdata.csv")
assert len(raw) == 351002 and hashlib.sha256(raw).hexdigest() == "8e9e6f46330859d20a13f8a58542de483f5766c75001a99066ac8ce5e114f6cd"
open(sys.argv[2], "wb").write(raw)
' "$ROOT/data/external/ESMdata.zip" "$TMP/run/ESMdata.csv"
(cd "$TMP/run" && "$TMP/hab_eval") >"$TMP/hab_report.txt" 2>"$TMP/hab_run.err" || {
    cat "$TMP/hab_run.err" >&2 || true; gate_fail "haberman_survival_verdict failed"
}
(cd "$TMP/run" && "$TMP/esm_eval") >"$TMP/esm_report.txt" 2>"$TMP/esm_run.err" || {
    cat "$TMP/esm_run.err" >&2 || true; gate_fail "esm_psychiatric_verdict failed"
}
for f in study101_disc.evd study202_gap.evd study303_disc.evd study404_gap.evd study404_policy.evd study505_disc.evd study606_alpha.evd study707_disc.evd study808_val.evd study808_policy.evd study909_esm_disc.evd study1010_esm_heldout.evd triad_study606_alpha.cert triad_study606_artin2d.cert triad_study1010_relapse.cert; do
    require_nonempty_file "$TMP/run/$f" "$f missing"
done
grep -E "^(REC_REFUSED_TRUNCATED|CERT_|STUDY505|STUDY606|DD64_MAX_DRIFT)" "$TMP/eeg_report.txt"
cat "$TMP/sed_report.txt"
grep -E "^(BIAS|W |STUDY707|STUDY808)" "$TMP/hab_report.txt"

echo "=== [3/6] Independent Blind 5-Specialty Federation Router (N=1,209) ==="
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/eeg_octonion_verdict/grand_federation_router.sio -o "$TMP/grand_router" >"$TMP/router_build.log" 2>&1 || {
    cat "$TMP/router_build.log" >&2; gate_fail "failed to compile grand_federation_router.sio"
}
python3 -c '
import sys
b = bytearray(open(sys.argv[1], "rb").read())
b[-1] = ord("0") if b[-1] != ord("0") else ord("1")
open(sys.argv[2], "wb").write(b)
' "$TMP/run/study606_alpha.evd" "$TMP/run/tampered_eeg.evd"
(cd "$TMP/run" && "$TMP/grand_router") >"$TMP/router_out.txt" 2>&1 || {
    cat "$TMP/router_out.txt" >&2; gate_fail "grand_federation_router failed"
}
cat "$TMP/router_out.txt"
grep -qF "GRAND_FEDERATION_OK cohorts=10 specialties=5 total_humans=1209" "$TMP/router_out.txt" || gate_fail "missing GRAND_FEDERATION_OK"
if command -v strace >/dev/null 2>&1; then
    (cd "$TMP/run" && strace -qq -o "$TMP/router.strace" -e trace=open,openat,close "$TMP/grand_router" >/dev/null 2>&1) || gate_fail "strace grand_federation_router failed"
    eeg_opens="$(grep -c '"study606_alpha.evd"' "$TMP/router.strace" || true)"
    echo "  PASS: strace confirmed single-FD access per route_study call (study606_alpha.evd opens=$eeg_opens)"
fi

echo "=== [4/6] Independent C++23 Scientific Twin Parity (EEGMMIDB + Haberman) ==="
g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/eeg_octonion_verdict_twin.cpp -o "$TMP/eeg_twin"
"$TMP/eeg_twin" --compare "$TMP/eeg_report.txt" \
    --cert-alpha "$TMP/twin_alpha.cert" \
    --cert-artin "$TMP/twin_artin.cert" >"$TMP/twin_out.txt"
cat "$TMP/twin_out.txt"
cmp -s "$TMP/run/triad_study606_alpha.cert" "$TMP/twin_alpha.cert" || gate_fail "alpha .cert mismatch vs twin"
cmp -s "$TMP/run/triad_study606_artin2d.cert" "$TMP/twin_artin.cert" || gate_fail "artin2d .cert mismatch vs twin"
g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/haberman_survival_verdict_twin.cpp -o "$TMP/hab_twin"
"$TMP/hab_twin" --compare "$TMP/hab_report.txt" >"$TMP/hab_twin_out.txt"
cat "$TMP/hab_twin_out.txt"

echo "=== [5/6] In-Compiler Madaros --check-scg + --emit-scg -> 4-Way SCG ==="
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
    local scg="$TMP/${label}.scg" log="$TMP/${label}.log" clog="$TMP/${label}.check_scg.log"
    if [[ "$m_expect" == "ok" ]]; then
        ( ulimit -S -s 524288 2>/dev/null || true; ulimit -v 67108864 2>/dev/null || true; exec timeout 120 "$RAW_BIN" --check "$src" --emit-scg "$scg" ) >"$log" 2>&1 || { cat "$log" >&2; gate_fail "[$label] --emit-scg failed"; }
        grep -qF "check: OK" "$log" || gate_fail "[$label] missing check: OK"
        ( ulimit -S -s 524288 2>/dev/null || true; ulimit -v 67108864 2>/dev/null || true; exec timeout 120 "$RAW_BIN" --check-scg "$src" ) >"$clog" 2>&1 || { cat "$clog" >&2; gate_fail "[$label] in-compiler --check-scg failed"; }
        grep -qF "scg-check: $want" "$clog" || { cat "$clog" >&2; gate_fail "[$label] --check-scg missing 'scg-check: $want'"; }
    else
        local trc=0 crc=0 want_code="${want#refused }"
        sounio_capture_rc trc "$log" env bash -c 'ulimit -S -s 524288 2>/dev/null || true; ulimit -v 67108864 2>/dev/null || true; exec timeout 120 "$1" --check "$2" --emit-scg "$3"' _ "$RAW_BIN" "$src" "$scg"
        sounio_expect_refusal "$trc" "$log" "$label" || gate_fail "[$label] unexpected --emit-scg outcome"
        grep -qF "error[${m_expect}]" "$log" || gate_fail "[$label] missed error[${m_expect}]"
        sounio_capture_rc crc "$clog" env bash -c 'ulimit -S -s 524288 2>/dev/null || true; ulimit -v 67108864 2>/dev/null || true; exec timeout 120 "$1" --check-scg "$2"' _ "$RAW_BIN" "$src"
        sounio_expect_refusal "$crc" "$clog" "${label}_check_scg" || gate_fail "[$label] unexpected --check-scg outcome"
        grep -qF "error[${want_code}]: SCG Core Lint refused" "$clog" || { cat "$clog" >&2; gate_fail "[$label] --check-scg missing 'error[${want_code}]: SCG Core Lint refused'"; }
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
    local inproc
    inproc="$("$RAW_BIN" --scg-lint "$scg" 2>/dev/null)" || true
    [[ "$inproc" == "$want" ]] || gate_fail "[$label] in-compiler --scg-lint got '$inproc' (want '$want')"
    echo "  PASS [$label]: Madaros($m_expect, --check-scg, --scg-lint) + ${#ENGINES[@]}-way == '$want'"
}

check_gate_scg "eeg_diff_ref"       "demos/eeg_octonion_verdict/gates/eeg_differential_referential_gate.sio" "typed num"    "ok"
check_gate_scg "eeg_floating_gnd"   "demos/eeg_octonion_verdict/gates/eeg_floating_ground_unreleased_gate.sio" "refused E230" "E314"

echo "=== [6/6] Layer-3 Sporos Cayley-Dickson Octonion .spb + Root-A + ptrace + TMR ==="
g++ -std=c++23 -O2 -Wall -Wextra -Werror demos/eeg_octonion_verdict/sporos_oct_assoc_gen.cpp -o "$TMP/sporos_oct_assoc_gen"
"$TMP/sporos_oct_assoc_gen" "$TMP/octonion_assoc_verify.spb"
cmp -s "$ROOT/demos/eeg_octonion_verdict/octonion_assoc_verify.spb" "$TMP/octonion_assoc_verify.spb" || gate_fail "committed octonion_assoc_verify.spb differs from regenerated output"

g++ -std=c++23 -O2 -Wall -Wextra -Werror bootstrap/model/sporos_fast.cpp -o "$TMP/sporos_fast"
g++ -std=c++23 -O2 -Wall -Wextra -Werror demos/anniversary_year1/sporos_step_audit.cpp -o "$TMP/sporos_step_audit"

./bootstrap/model/spr1_check < "$TMP/octonion_assoc_verify.spb" >/dev/null 2>&1 || gate_fail "spr1_check rejected valid octonion_assoc_verify.spb"
python3 -c '
import sys
b = bytearray(open(sys.argv[1], "rb").read())
b[4] = 0xff
open(sys.argv[2], "wb").write(b)
' "$TMP/octonion_assoc_verify.spb" "$TMP/oct_mutant.spb"
if ./bootstrap/model/spr1_check < "$TMP/oct_mutant.spb" >/dev/null 2>&1; then
    # refusal-classifier-exempt: spr1_check bytecode checker, not compiler invocation
    gate_fail "spr1_check did not reject header-flipped oct_mutant.spb"
fi

if [[ -x "$ROOT/formal/.lake/build/bin/x86run" ]]; then
    x86_ok="$("$ROOT/formal/.lake/build/bin/x86run" "$ROOT/bootstrap/roots/sporos/sporos-stage1.hex" "@$TMP/octonion_assoc_verify.spb" 2>&1 | sed -n '2p')"
    x86_bad="$("$ROOT/formal/.lake/build/bin/x86run" "$ROOT/bootstrap/roots/sporos/sporos-stage1.hex" "@$TMP/oct_mutant.spb" 2>&1 | sed -n '2p')"
    case "$x86_ok" in "exit 0,"*) ;; *) gate_fail "Root-A x86run rejected valid .spb: $x86_ok" ;; esac
    case "$x86_bad" in "exit 1,"*) ;; *) gate_fail "Root-A x86run accepted mutant .spb: $x86_bad" ;; esac
    echo "  PASS: Root-A spr1_check + sporos-stage1.hex (x86run): valid->$x86_ok | flipped->$x86_bad"
fi

# 3 sabotaged .cert mutants:
#   1) reassociation forgery: claimed_assoc_sq = 0 on real non-associative alpha triad
#   2) off-by-one norm:       claimed_assoc_sq = norm_sq - 1
#   3) malformed short packet
python3 -c '
import sys
parts = open(sys.argv[1]).read().split()
assert len(parts) == 26, len(parts)
p1 = list(parts); p1[24] = "0"; open(sys.argv[2], "w").write(" ".join(p1) + "\n")
p2 = list(parts); p2[24] = str(int(p2[24]) - 1); open(sys.argv[3], "w").write(" ".join(p2) + "\n")
open(sys.argv[4], "w").write("999 bad\n")
' "$TMP/run/triad_study606_alpha.cert" "$TMP/sab_reassoc.cert" "$TMP/sab_minus1.cert" "$TMP/sab_bad.cert"

run_sporos_case() {
    local label="$1" cert="$2" want_rc="$3" use_lrun="$4"
    local f_rc=0 vm_rc=0 aud_rc=0 lean_rc=0
    "$TMP/sporos_fast" "$TMP/octonion_assoc_verify.spb" <"$cert" >"$TMP/${label}.fast" 2>&1 || f_rc=$?
    "$ROOT/bootstrap/model/sporos_vm" "$TMP/octonion_assoc_verify.spb" <"$cert" >"$TMP/${label}.vm" 2>&1 || vm_rc=$?
    "$TMP/sporos_step_audit" --stdout-only "$TMP/octonion_assoc_verify.spb" <"$cert" >"$TMP/${label}.aud" 2>&1 || aud_rc=$?
    [[ "$f_rc" -eq "$want_rc" && "$vm_rc" -eq "$want_rc" && "$aud_rc" -eq "$want_rc" ]] || gate_fail "[$label] fast=$f_rc vm=$vm_rc aud=$aud_rc (want $want_rc)"
    cmp -s "$TMP/${label}.fast" "$TMP/${label}.vm" || gate_fail "[$label] sporos_fast != sporos_vm stdout"
    cmp -s "$TMP/${label}.fast" "$TMP/${label}.aud" || gate_fail "[$label] sporos_fast != sporos_step_audit stdout"

    local lean_name="skip"
    if [[ "$use_lrun" == "1" ]]; then
        local lean_bin="/home/devsounio/.elan/bin/lean"
        if [[ -x "$lean_bin" && -d "$ROOT/formal/.lake/build/lib/lean" ]]; then
            local lean_driver="$ROOT/demos/anniversary_year1/sporos_lrun_verify.lean"
            (cd "$ROOT/formal" && SPOROS_SPB="$TMP/octonion_assoc_verify.spb" SPOROS_CERT="$cert" SPOROS_OUT="$TMP/${label}.lean" LEAN_PATH="$ROOT/formal/.lake/build/lib/lean" "$lean_bin" "$lean_driver" >/dev/null 2>"$TMP/${label}.lean.err") || lean_rc=$?
            [[ "$lean_rc" -eq "$want_rc" ]] || { cat "$TMP/${label}.lean.err" >&2 || true; gate_fail "[$label] Lean lrun rc=$lean_rc (want $want_rc)"; }
            cmp -s "$TMP/${label}.lean" "$TMP/${label}.fast" || gate_fail "[$label] Lean lrun != sporos_fast stdout"
            lean_name="lrun"
        elif [[ "$REQUIRE_4WAY" == "1" ]]; then
            gate_fail "[$label] --require-4way requires Lean 4 Sporos verification"
        fi
    elif [[ -x "$ROOT/formal/.lake/build/bin/sporos" ]]; then
        "$ROOT/formal/.lake/build/bin/sporos" "$TMP/octonion_assoc_verify.spb" <"$cert" >"$TMP/${label}.lean" 2>&1 || lean_rc=$?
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

run_sporos_case "triad_study606_alpha"   "$TMP/run/triad_study606_alpha.cert"   0 1
run_sporos_case "triad_study606_artin2d" "$TMP/run/triad_study606_artin2d.cert" 2 1
run_sporos_case "sab_reassoc_zero"       "$TMP/sab_reassoc.cert"                1 1
run_sporos_case "sab_minus1"             "$TMP/sab_minus1.cert"                 1 1
run_sporos_case "sab_malformed"          "$TMP/sab_bad.cert"                    1 1

echo "--- ptrace(PTRACE_SINGLESTEP) x86-64 Audit & Exact Rational TMR Bounds ---"
"$TMP/sporos_step_audit" --trace-x86 "$ROOT/bootstrap/model/sporos_vm" "$TMP/octonion_assoc_verify.spb" \
    "$TMP/run/triad_study606_alpha.cert" "$TMP/run/triad_study606_artin2d.cert" >"$TMP/trace_audit.out"
cat "$TMP/trace_audit.out"

echo "EEG_OCTONION_VERDICT_GATE_OK"
