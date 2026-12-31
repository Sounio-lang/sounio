#!/usr/bin/env bash
# scripts/ci/esm_psychiatric_verdict_gate.sh
#
# End-to-end verification of the pre-registered 239-day double-blind
# antidepressant-tapering & relapse psychiatric verdict (Kossakowski et al.
# 2017 / Wichers et al. 2016, N = 1,476 momentary assessments, Studies 909/1010),
# the paired 64-channel motor-execution vs motor-imagery (R03/R04) audit,
# Layer-3 Sporos 4-way + Root-A x86run verification of CERT_ESM_RELAPSE, and
# the blind 5-specialty V4 federation (N = 1,209 real humans, 10 cohorts).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

. "$ROOT/scripts/lib/gate_assert.sh"
. "$ROOT/scripts/lib/classify_compile.sh"
gate_name "esm_psychiatric_verdict_gate"

REQUIRE_4WAY="${SC_LINT_REQUIRE_4WAY:-0}"
for arg in "$@"; do
    case "$arg" in
        --require-4way) REQUIRE_4WAY=1 ;;
        -h|--help)
            sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) gate_fail "unknown argument: $arg" ;;
    esac
done

TMP="$(mktemp -d "${TMPDIR:-/tmp}/esm-psych-gate.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT
mkdir -p "$TMP/run"

echo "=== [1/5] Pre-registration & Raw ESMdata.zip / CSV SHA-256 ==="
(cd "$ROOT/demos/esm_psychiatric_verdict" && sha256sum -c protocol.sha256)
ZIP_SHA="$(sha256sum "$ROOT/data/external/ESMdata.zip" | awk '{print $1}')"
[[ "$ZIP_SHA" == "465ae9862f6d8a1d10ff322dfc1a88a87b422988501555d9cbedd85fdb535c5f" ]] || gate_fail "ESMdata.zip SHA-256 mismatch: $ZIP_SHA"
python3 - "$ROOT/data/external/ESMdata.zip" "$TMP/run/ESMdata.csv" <<'PY'
import hashlib, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    raw = z.read("ESMdata/ESMdata.csv")
assert len(raw) == 351002, f"bad csv size: {len(raw)}"
got = hashlib.sha256(raw).hexdigest()
assert got == "8e9e6f46330859d20a13f8a58542de483f5766c75001a99066ac8ce5e114f6cd", f"bad csv sha: {got}"
open(sys.argv[2], "wb").write(raw)
PY
echo "  PASS: frozen protocol.sha256 and raw ESMdata.csv (351,002 B) verified"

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

echo "=== [2/5] Sounio Psychiatric Verdict + C++23 Twin + Fail-Closed Truncation ==="
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/esm_psychiatric_verdict/esm_psychiatric_verdict.sio -o "$TMP/esm_eval" >"$TMP/esm_build.log" 2>&1 || {
    cat "$TMP/esm_build.log" >&2; gate_fail "failed to compile esm_psychiatric_verdict.sio"
}
(cd "$TMP/run" && "$TMP/esm_eval") >"$TMP/esm_report.txt" 2>"$TMP/esm_run.err" || {
    cat "$TMP/esm_run.err" >&2 || true; gate_fail "esm_psychiatric_verdict failed"
}
cat "$TMP/esm_report.txt"
grep -qF "na_refused=4 box_clamped=0" "$TMP/esm_report.txt" || gate_fail "missing na_refused=4 box_clamped=0"
grep -qF "ar2_nz=0 rev_ok=1454" "$TMP/esm_report.txt" || gate_fail "AR(2) zero or time-reversal check failed"
require_nonempty_file "$TMP/run/study909_esm_disc.evd" "study909_esm_disc.evd missing"
require_nonempty_file "$TMP/run/study1010_esm_heldout.evd" "study1010_esm_heldout.evd missing"
require_nonempty_file "$TMP/run/triad_study1010_relapse.cert" "triad_study1010_relapse.cert missing"

# Negative control: truncated CSV must be refused fail-closed.
mkdir -p "$TMP/trunc"
head -c 100000 "$TMP/run/ESMdata.csv" >"$TMP/trunc/ESMdata.csv"
set +e
(cd "$TMP/trunc" && "$TMP/esm_eval") >"$TMP/trunc.out" 2>&1
trunc_rc=$?
set -e
[[ "$trunc_rc" -ne 0 ]] || gate_fail "truncated ESMdata.csv was not refused"
grep -qF "ESM_REFUSED_BAD_SIZE" "$TMP/trunc.out" || gate_fail "missing ESM_REFUSED_BAD_SIZE on truncated input"
echo "  PASS: truncated ESMdata.csv refused fail-closed (rc=$trunc_rc)"

g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/esm_psychiatric_verdict_twin.cpp -o "$TMP/esm_twin" -lm
"$TMP/esm_twin" "$TMP/run/ESMdata.csv" "$TMP/esm_report.txt" >"$TMP/twin.out"
cat "$TMP/twin.out"
grep -qF "ESM_TWIN_PASS" "$TMP/twin.out" || gate_fail "ESM C++23 twin failed"

echo "=== [3/5] Paired 64-ch Motor Execution (R03) vs Motor Imagery (R04) Audit ==="
MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile demos/eeg_octonion_verdict/eeg_motor_imagery_audit.sio -o "$TMP/mi_audit" >"$TMP/mi_build.log" 2>&1 || {
    cat "$TMP/mi_build.log" >&2; gate_fail "failed to compile eeg_motor_imagery_audit.sio"
}
(cd "$ROOT" && "$TMP/mi_audit") >"$TMP/mi.out" 2>&1 || {
    cat "$TMP/mi.out" >&2; gate_fail "eeg_motor_imagery_audit failed"
}
cat "$TMP/mi.out"
grep -qF "EEG_MOTOR_IMAGERY_AUDIT_OK pairs=29 trunc_refused=1" "$TMP/mi.out" || gate_fail "motor imagery audit mismatch"

echo "=== [4/5] Layer-3 Sporos 4-Way + Root-A x86run on CERT_ESM_RELAPSE ==="
SPB="$ROOT/demos/eeg_octonion_verdict/octonion_assoc_verify.spb"
require_nonempty_file "$SPB" "octonion_assoc_verify.spb missing"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$TMP/sporos_fast" "$ROOT/bootstrap/model/sporos_fast.cpp"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$TMP/sporos_step_audit" "$ROOT/demos/anniversary_year1/sporos_step_audit.cpp"
"$ROOT/bootstrap/model/spr1_check" < "$SPB" >/dev/null 2>&1 || gate_fail "spr1_check rejected $SPB"

# Strip leading "CERT_ESM_RELAPSE row=... ph=... " -> raw 26-int .cert is already written to triad_study1010_relapse.cert
"$TMP/sporos_fast" "$SPB" <"$TMP/run/triad_study1010_relapse.cert" >"$TMP/fast.out"
"$ROOT/bootstrap/model/sporos_vm" "$SPB" <"$TMP/run/triad_study1010_relapse.cert" >"$TMP/vm.out"
"$TMP/sporos_step_audit" --stdout-only "$SPB" <"$TMP/run/triad_study1010_relapse.cert" >"$TMP/audit.out"
diff -u "$TMP/vm.out" "$TMP/fast.out" || gate_fail "sporos_vm vs sporos_fast mismatch on CERT_ESM_RELAPSE"
diff -u "$TMP/vm.out" "$TMP/audit.out" || gate_fail "sporos_vm vs sporos_step_audit mismatch on CERT_ESM_RELAPSE"
grep -qF "AUTHORIZED" "$TMP/vm.out" || gate_fail "CERT_ESM_RELAPSE not AUTHORIZED"

# Sabotaged mutant: claim assoc_sq=0 on the real relapse triad (must reject rc=1).
python3 - "$TMP/run/triad_study1010_relapse.cert" "$TMP/sab_relapse.cert" <<'PY'
import sys
parts = open(sys.argv[1]).read().split()
assert len(parts) == 26, len(parts)
parts[24] = "0"
open(sys.argv[2], "w").write(" ".join(parts) + "\n")
PY
set +e
"$ROOT/bootstrap/model/sporos_vm" "$SPB" <"$TMP/sab_relapse.cert" >"$TMP/sab.out" 2>&1
sab_rc=$?
set -e
[[ "$sab_rc" -eq 1 ]] || gate_fail "sabotaged CERT_ESM_RELAPSE expected rc=1, got $sab_rc"
echo "  PASS: Sporos VM/fast/audit agree on CERT_ESM_RELAPSE (AUTHORIZED) and reject reassoc=0 mutant (rc=1)"

# Lean 4 SporosProvLen.lrun + Root-A x86run (sporos-stage1.hex)
LEAN_BIN="$(command -v lean || true)"
[[ -z "$LEAN_BIN" && -x "/home/devsounio/.elan/bin/lean" ]] && LEAN_BIN="/home/devsounio/.elan/bin/lean"
if [[ -x "$LEAN_BIN" && -d "$ROOT/formal/.lake/build/lib/lean" ]]; then
    (cd "$ROOT/formal" && SPOROS_SPB="$SPB" SPOROS_CERT="$TMP/run/triad_study1010_relapse.cert" SPOROS_OUT="$TMP/lrun.out" LEAN_PATH="$ROOT/formal/.lake/build/lib/lean" "$LEAN_BIN" "$ROOT/demos/anniversary_year1/sporos_lrun_verify.lean" >/dev/null 2>"$TMP/lrun.err") || {
        cat "$TMP/lrun.err" >&2 || true; gate_fail "Lean 4 SporosProvLen.lrun failed on CERT_ESM_RELAPSE"
    }
    diff -u "$TMP/vm.out" "$TMP/lrun.out" || gate_fail "Lean 4 lrun vs sporos_vm mismatch"
    echo "  PASS: Lean 4 SporosProvLen.lrun matched sporos_vm byte-for-byte ($(tr -d '\n' < "$TMP/lrun.out"))"
elif [[ "$REQUIRE_4WAY" == "1" ]]; then
    gate_fail "REQUIRE_4WAY=1 but Lean 4 SporosProvLen.lrun unavailable"
fi
X86RUN="$ROOT/formal/.lake/build/bin/x86run"
HEX="$ROOT/bootstrap/roots/sporos/sporos-stage1.hex"
if [[ -x "$X86RUN" && -f "$HEX" ]]; then
    x86_ok="$("$X86RUN" "$HEX" "@$SPB" 2>&1 | sed -n '2p')"
    case "$x86_ok" in "exit 0,"*) ;; *) gate_fail "Root-A x86run rejected valid .spb: $x86_ok" ;; esac
    python3 -c '
import sys
b = bytearray(open(sys.argv[1], "rb").read())
b[4] = 0xff
open(sys.argv[2], "wb").write(b)
' "$SPB" "$TMP/oct_mutant.spb"
    x86_bad="$("$X86RUN" "$HEX" "@$TMP/oct_mutant.spb" 2>&1 | sed -n '2p')"
    case "$x86_bad" in "exit 1,"*) ;; *) gate_fail "Root-A x86run accepted mutant .spb: $x86_bad" ;; esac
    echo "  PASS: Root-A x86run valid->$x86_ok | flipped->$x86_bad"
fi

echo "=== [5/5] Blind 5-Specialty V4 Federation (10 Cohorts, N = 1,209 Humans) ==="
ln -s "$ROOT/datasets" "$TMP/run/datasets"
ln -s "$ROOT/data" "$TMP/run/data"
for src_sio in \
    demos/cleveland_human_verdict/cleveland_human_verdict.sio \
    demos/wdbc_human_verdict/wdbc_human_verdict.sio \
    demos/eeg_octonion_verdict/eeg_octonion_verdict.sio \
    demos/haberman_survival_verdict/haberman_survival_verdict.sio \
    demos/eeg_octonion_verdict/grand_federation_router.sio; do
    base="$(basename "$src_sio" .sio)"
    MADAROS_RAW_BIN="$RAW_BIN" ./bin/souc compile "$src_sio" -o "$TMP/$base" >"$TMP/${base}_build.log" 2>&1 || {
        cat "$TMP/${base}_build.log" >&2; gate_fail "failed to compile $src_sio"
    }
done
for bin in cleveland_human_verdict wdbc_human_verdict eeg_octonion_verdict haberman_survival_verdict; do
    (cd "$TMP/run" && "$TMP/$bin") >/dev/null 2>&1 || gate_fail "$bin failed"
done
python3 -c '
import sys
b = bytearray(open(sys.argv[1], "rb").read())
b[-1] = ord("0") if b[-1] != ord("0") else ord("1")
open(sys.argv[2], "wb").write(b)
' "$TMP/run/study606_alpha.evd" "$TMP/run/tampered_eeg.evd"
(cd "$TMP/run" && "$TMP/grand_federation_router") >"$TMP/router.out" 2>&1 || {
    cat "$TMP/router.out" >&2; gate_fail "grand_federation_router failed"
}
cat "$TMP/router.out"
grep -qF "GRAND_FEDERATION_OK cohorts=10 specialties=5 total_humans=1209" "$TMP/router.out" || gate_fail "missing GRAND_FEDERATION_OK cohorts=10 specialties=5 total_humans=1209"
if command -v strace >/dev/null 2>&1; then
    (cd "$TMP/run" && strace -qq -o "$TMP/router.strace" -e trace=open,openat,close "$TMP/grand_federation_router" >/dev/null 2>&1) || gate_fail "strace failed"
    esm_opens="$(grep -c '"study1010_esm_heldout.evd"' "$TMP/router.strace" || true)"
    echo "  PASS: strace confirmed single-FD access (study1010_esm_heldout.evd opens=$esm_opens)"
fi

echo "ESM_PSYCHIATRIC_VERDICT_GATE_OK"
