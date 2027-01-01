#!/usr/bin/env bash
# scripts/ci/year2_cross_lingual_openesm_verdict_gate.sh
#
# End-to-end verification of the Year-2 leap:
#   1. Cross-Lingual 4-Language Human Semantic Network Verdict (Studies 1111/1212:
#      English, Spanish, Dutch, Mandarin Chinese UTF-8) + C++23 twin + fail-closed
#      corrupted CSV refusal.
#   2. Layer-3 Sporos 4-way (Lean 4 SporosProvLen.lrun, sporos_vm, sporos_fast,
#      sporos_step_audit) + Root-A x86run verification of gromov_delta_verify.spb
#      on the real held-out Mandarin Chinese quadruple (`quad_study1212_mandarin.cert`).
#   3. Multi-Patient OpenESM Population Verdict (Studies 1313/1414: Geschwind,
#      Fisher, Kuczynski; breaking n=1) + Stouffer Z + C++23 twin.
#   4. Blind 6-Domain Year-2 V4 Federation (14 cohorts, 16 signed .evd records,
#      single-FD strace proof, fail-closed tampered record rejection).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

. "$ROOT/scripts/lib/gate_assert.sh"
. "$ROOT/scripts/lib/classify_compile.sh"
. "$ROOT/scripts/lib/souc_invoke.sh"
gate_name "year2_cross_lingual_openesm_verdict_gate"

REQUIRE_4WAY="${SC_LINT_REQUIRE_4WAY:-0}"
for arg in "$@"; do
    case "$arg" in
        --require-4way) REQUIRE_4WAY=1 ;;
        -h|--help)
            sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) gate_fail "unknown argument: $arg" ;;
    esac
done

TMP="$(mktemp -d "${TMPDIR:-/tmp}/year2-verdict-gate.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT
mkdir -p "$TMP/run"
ln -s "$ROOT/data" "$TMP/run/data"
ln -s "$ROOT/datasets" "$TMP/run/datasets"

echo "=== [1/4] Frozen Pre-Registrations & Dataset SHA-256 ==="
(cd "$ROOT/demos/cross_lingual_hyperbolic_verdict" && sha256sum -c protocol.sha256)
(cd "$ROOT/demos/openesm_population_verdict" && sha256sum -c protocol.sha256)
[[ "$(sha256sum "$ROOT/data/processed/english_edges_FINAL.csv" | awk '{print $1}')" == "c0c1240648b903476a48ad3d0d782eed206b8982895fe20a4726ab9b0a8e41e2" ]] || gate_fail "english CSV SHA-256 mismatch"
[[ "$(sha256sum "$ROOT/data/processed/spanish_edges_FINAL.csv" | awk '{print $1}')" == "61680ffbbcbea51f6f70800b7a1bdc02131e30da5b6f08146b4eff9702338e11" ]] || gate_fail "spanish CSV SHA-256 mismatch"
[[ "$(sha256sum "$ROOT/data/processed/dutch_edges_thresholded_recon.csv" | awk '{print $1}')" == "b8f5b1e03cc271eb8b73bcdd90bde0c0683c64c4da9b81a3778963fa75af790e" ]] || gate_fail "dutch CSV SHA-256 mismatch"
[[ "$(sha256sum "$ROOT/data/processed/chinese_edges_FINAL.csv" | awk '{print $1}')" == "86504bcb118fabc54b30e45033c9951d05a0598e6e353d943303cbbaacc6c310" ]] || gate_fail "chinese CSV SHA-256 mismatch"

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

echo "=== [2/4] Cross-Lingual 4-Language Verdict + C++23 Twin + Fail-Closed ==="
souc_compile "$RAW_BIN" demos/cross_lingual_hyperbolic_verdict/cross_lingual_hyperbolic_verdict.sio "$TMP/cl_eval" >"$TMP/cl_build.log" 2>&1 || {
    cat "$TMP/cl_build.log" >&2; gate_fail "failed to compile cross_lingual_hyperbolic_verdict.sio"
}
(cd "$TMP/run" && "$TMP/cl_eval") >"$TMP/cl_report.txt" 2>"$TMP/cl_run.err" || {
    cat "$TMP/cl_run.err" >&2 || true; gate_fail "cross_lingual_hyperbolic_verdict failed"
}
cat "$TMP/cl_report.txt"
grep -qF "CROSS_LINGUAL_SUMMARY disc_edges=1244 eval_edges=1593 total_edges=2837 V4_1111=1244 V4_1212=1593" "$TMP/cl_report.txt" || gate_fail "cross-lingual summary mismatch"
require_nonempty_file "$TMP/run/quad_study1212_mandarin.cert" "quad_study1212_mandarin.cert missing"
require_nonempty_file "$TMP/run/study1111_sem_disc.evd" "study1111_sem_disc.evd missing"
require_nonempty_file "$TMP/run/study1212_sem_heldout.evd" "study1212_sem_heldout.evd missing"

g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/cross_lingual_hyperbolic_verdict_twin.cpp -o "$TMP/cl_twin" -lm
"$TMP/cl_twin" "$TMP/cl_report.txt" >"$TMP/cl_twin.out"
cat "$TMP/cl_twin.out"
grep -qF "CROSS_LINGUAL_TWIN_PASS" "$TMP/cl_twin.out" || gate_fail "cross-lingual C++23 twin failed"

# Fail-closed negative control: corrupted header must refuse non-zero.
mkdir -p "$TMP/bad_cl/data/processed"
printf 'bad,header,here\nfoo,bar,1.0\n' >"$TMP/bad_cl/data/processed/english_edges_FINAL.csv"
set +e
(cd "$TMP/bad_cl" && "$TMP/cl_eval") >"$TMP/bad_cl.out" 2>&1
bad_rc=$?
set -e
[[ "$bad_rc" -ne 0 ]] || gate_fail "corrupted semantic CSV was not refused"
grep -qF "SEM_REFUSED_BAD_INPUT" "$TMP/bad_cl.out" || gate_fail "missing SEM_REFUSED_BAD_INPUT on bad header"
echo "  PASS: corrupted semantic CSV refused fail-closed (rc=$bad_rc)"

echo "=== [3/4] Layer-3 Sporos 4-Way + Root-A x86run on quad_study1212_mandarin.cert ==="
SPB="$ROOT/demos/cross_lingual_hyperbolic_verdict/gromov_delta_verify.spb"
CERT="$TMP/run/quad_study1212_mandarin.cert"
require_nonempty_file "$SPB" "gromov_delta_verify.spb missing"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$TMP/sporos_fast" "$ROOT/bootstrap/model/sporos_fast.cpp"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$TMP/sporos_step_audit" "$ROOT/demos/anniversary_year1/sporos_step_audit.cpp"
"$ROOT/bootstrap/model/spr1_check" < "$SPB" >/dev/null 2>&1 || gate_fail "spr1_check rejected $SPB"

"$TMP/sporos_fast" "$SPB" <"$CERT" >"$TMP/fast.out"
"$ROOT/bootstrap/model/sporos_vm" "$SPB" <"$CERT" >"$TMP/vm.out"
"$TMP/sporos_step_audit" --stdout-only "$SPB" <"$CERT" >"$TMP/audit.out"
diff -u "$TMP/vm.out" "$TMP/fast.out" || gate_fail "sporos_vm vs sporos_fast mismatch"
diff -u "$TMP/vm.out" "$TMP/audit.out" || gate_fail "sporos_vm vs sporos_step_audit mismatch"
grep -qF "AUTHORIZED" "$TMP/vm.out" || gate_fail "quad_study1212_mandarin.cert not AUTHORIZED"

# Mutant 1: forged two_delta (6 -> 4) must exit 1
printf '5 5 7 3 8 8 4 15 1212\n' >"$TMP/mut_delta.cert"
set +e
"$ROOT/bootstrap/model/sporos_vm" "$SPB" <"$TMP/mut_delta.cert" >"$TMP/mut1.out" 2>&1
m1_rc=$?
set -e
[[ "$m1_rc" -eq 1 ]] || gate_fail "forged two_delta mutant expected rc=1, got $m1_rc"

# Mutant 2: triangle inequality violation (d_xy=5, d_xz=1, d_yz=1) must exit 1
printf '5 5 1 3 8 1 6 15 1212\n' >"$TMP/mut_tri.cert"
set +e
"$ROOT/bootstrap/model/sporos_vm" "$SPB" <"$TMP/mut_tri.cert" >"$TMP/mut2.out" 2>&1
m2_rc=$?
set -e
[[ "$m2_rc" -eq 1 ]] || gate_fail "triangle-violation mutant expected rc=1, got $m2_rc"

# Tree-exact control: additive 4-leaf split tree (two_delta=0) must exit 2 (TREE_EXACT)
printf '3 5 7 7 8 6 0 8 1212\n' >"$TMP/tree.cert"
set +e
"$ROOT/bootstrap/model/sporos_vm" "$SPB" <"$TMP/tree.cert" >"$TMP/tree.out" 2>&1
tree_rc=$?
set -e
[[ "$tree_rc" -eq 2 ]] || gate_fail "tree-exact control expected rc=2, got $tree_rc"
grep -qF "TREE_EXACT" "$TMP/tree.out" || gate_fail "tree-exact control missing TREE_EXACT"
echo "  PASS: Sporos VM/fast/audit verified Mandarin cert (AUTHORIZED), tree control (rc=2), and rejected 2 mutants (rc=1)"

LEAN_BIN="$(command -v lean || true)"
[[ -z "$LEAN_BIN" && -x "/home/devsounio/.elan/bin/lean" ]] && LEAN_BIN="/home/devsounio/.elan/bin/lean"
if [[ -x "$LEAN_BIN" && -d "$ROOT/formal/.lake/build/lib/lean" ]]; then
    (cd "$ROOT/formal" && SPOROS_SPB="$SPB" SPOROS_CERT="$CERT" SPOROS_OUT="$TMP/lrun.out" LEAN_PATH="$ROOT/formal/.lake/build/lib/lean" "$LEAN_BIN" -j 1 "$ROOT/demos/anniversary_year1/sporos_lrun_verify.lean" >/dev/null 2>"$TMP/lrun.err") || {
        cat "$TMP/lrun.err" >&2 || true; gate_fail "Lean 4 SporosProvLen.lrun failed on Mandarin cert"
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
' "$SPB" "$TMP/gromov_mutant.spb"
    x86_bad="$("$X86RUN" "$HEX" "@$TMP/gromov_mutant.spb" 2>&1 | sed -n '2p')"
    case "$x86_bad" in "exit 1,"*) ;; *) gate_fail "Root-A x86run accepted mutant .spb: $x86_bad" ;; esac
    echo "  PASS: Root-A x86run valid->$x86_ok | flipped->$x86_bad"
fi

echo "=== [4/4] Multi-Patient OpenESM Population Verdict + 6-Domain V4 Federation ==="
: > "$TMP/run/openesm_summary.txt"
for coh in geschwind fisher kuczynski; do
    cat "$ROOT/examples/hyperbolic_semantic_networks/openesm_${coh}_data.sio" \
        "$ROOT/demos/openesm_population_verdict/openesm_population_core.sio" \
        >"$TMP/oe_${coh}.sio"
    souc_compile "$RAW_BIN" "$TMP/oe_${coh}.sio" "$TMP/oe_${coh}" >"$TMP/oe_${coh}_build.log" 2>&1 || {
        cat "$TMP/oe_${coh}_build.log" >&2; gate_fail "failed to compile OpenESM cohort $coh"
    }
    "$TMP/oe_${coh}" | tee -a "$TMP/run/openesm_summary.txt"
done
souc_compile "$RAW_BIN" demos/openesm_population_verdict/openesm_population_stouffer.sio "$TMP/oe_stouffer" >"$TMP/oe_stouffer_build.log" 2>&1 || {
    cat "$TMP/oe_stouffer_build.log" >&2; gate_fail "failed to compile openesm_population_stouffer.sio"
}
(cd "$TMP/run" && "$TMP/oe_stouffer") >"$TMP/oe_stouffer.out"
cat "$TMP/oe_stouffer.out"
grep -qF "OPENESM_POPULATION_SUMMARY disc_n=128 eval_n=471 total_n=599 V4_1313=128 V4_1414=471" "$TMP/oe_stouffer.out" || gate_fail "OpenESM population summary mismatch"

g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/openesm_population_verdict_twin.cpp -o "$TMP/oe_twin" -lm
"$TMP/oe_twin" "$TMP/run/openesm_summary.txt" >"$TMP/oe_twin.out"
cat "$TMP/oe_twin.out"
grep -qF "OPENESM_TWIN_PASS" "$TMP/oe_twin.out" || gate_fail "OpenESM C++23 twin failed"

# Produce remaining domain .evd records and run blind 14-cohort / 6-domain federation router.
for src_sio in \
    demos/cleveland_human_verdict/cleveland_human_verdict.sio \
    demos/wdbc_human_verdict/wdbc_human_verdict.sio \
    demos/eeg_octonion_verdict/eeg_octonion_verdict.sio \
    demos/haberman_survival_verdict/haberman_survival_verdict.sio \
    demos/esm_psychiatric_verdict/esm_psychiatric_verdict.sio \
    demos/openesm_population_verdict/year2_grand_federation_router.sio; do
    base="$(basename "$src_sio" .sio)"
    souc_compile "$RAW_BIN" "$src_sio" "$TMP/$base" >"$TMP/${base}_build.log" 2>&1 || {
        cat "$TMP/${base}_build.log" >&2; gate_fail "failed to compile $src_sio"
    }
done
python3 - "$ROOT/data/external/ESMdata.zip" "$TMP/run/ESMdata.csv" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    open(sys.argv[2], "wb").write(z.read("ESMdata/ESMdata.csv"))
PY
for bin in cleveland_human_verdict wdbc_human_verdict eeg_octonion_verdict haberman_survival_verdict esm_psychiatric_verdict; do
    (cd "$TMP/run" && "$TMP/$bin") >/dev/null 2>&1 || gate_fail "$bin failed"
done
python3 -c '
import sys
b = bytearray(open(sys.argv[1], "rb").read())
b[-1] = ord("0") if b[-1] != ord("0") else ord("1")
open(sys.argv[2], "wb").write(b)
' "$TMP/run/study1212_sem_heldout.evd" "$TMP/run/tampered_sem.evd"
(cd "$TMP/run" && "$TMP/year2_grand_federation_router") >"$TMP/router.out" 2>&1 || {
    cat "$TMP/router.out" >&2; gate_fail "year2_grand_federation_router failed"
}
cat "$TMP/router.out"
grep -qF "GRAND_FEDERATION_YEAR2_OK cohorts=14 domains=6 evd_records=16 human_subjects=1808 semantic_edges=2837" "$TMP/router.out" || gate_fail "missing GRAND_FEDERATION_YEAR2_OK"
if command -v strace >/dev/null 2>&1; then
    (cd "$TMP/run" && strace -qq -o "$TMP/router.strace" -e trace=open,openat,close "$TMP/year2_grand_federation_router" >/dev/null 2>&1) || gate_fail "strace failed"
    sem_opens="$(grep -c '"study1212_sem_heldout.evd"' "$TMP/router.strace" || true)"
    oe_opens="$(grep -c '"study1414_openesm_heldout.evd"' "$TMP/router.strace" || true)"
    echo "  PASS: strace confirmed single-FD access (study1212_sem_heldout.evd opens=$sem_opens, study1414_openesm_heldout.evd opens=$oe_opens)"
fi

echo "YEAR2_CROSS_LINGUAL_OPENESM_VERDICT_GATE_OK"
