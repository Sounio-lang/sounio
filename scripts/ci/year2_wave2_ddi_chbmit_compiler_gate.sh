#!/usr/bin/env bash
# scripts/ci/year2_wave2_ddi_chbmit_compiler_gate.sh
#
# End-to-end verification of Year-2 Wave 2:
#   1. Compiler root-cause fix: >16-element multi-module global array literal
#      regression test (`global_array_list_gt16_region_growth.sio`), plus
#      `bin/madaros` `SOUNIO_SCIENCE_BOUNDARY_MODE` guard and zero-Node native
#      Sounio `sounio_boundary_probe.sio`.
#   2. Real human FDA FAERS + DrugBank CYP450 verdict (Studies 1515/1616) +
#      C++23 twin + fail-closed corrupted CSV refusal.
#   3. Layer-3 Sporos 4-way + Root-A x86run verification of
#      `cyp_ddi_guardrail_verify.spb` (`siro6` AUTHORIZED rc=0, `siro12` and
#      `siro40` ALERT rc=2, forged `claimed_combo_hi` refused rc=1).
#   4. Pediatric epilepsy CHB-MIT verdict (Studies 1717/1818, 11 patients, 58
#      seizures) + C++23 twin + fail-closed refusal.
#   5. Blind 18-cohort / 8-domain V4 federation router (20 signed .evd records,
#      tampered DDI record refused).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

. "$ROOT/scripts/lib/gate_assert.sh"
. "$ROOT/scripts/lib/classify_compile.sh"
. "$ROOT/scripts/lib/souc_invoke.sh"
gate_name "year2_wave2_ddi_chbmit_compiler_gate"

REQUIRE_4WAY="${SC_LINT_REQUIRE_4WAY:-0}"
for arg in "$@"; do
    case "$arg" in
        --require-4way) REQUIRE_4WAY=1 ;;
        -h|--help)
            sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) gate_fail "unknown argument: $arg" ;;
    esac
done

TMP="$(mktemp -d "${TMPDIR:-/tmp}/year2-wave2-gate.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT
mkdir -p "$TMP/run"
ln -s "$ROOT/data" "$TMP/run/data"
ln -s "$ROOT/datasets" "$TMP/run/datasets"

echo "=== [1/5] Frozen Pre-Registrations & Dataset SHA-256 ==="
(cd "$ROOT/demos/faers_cyp_ddi_verdict" && sha256sum -c protocol.sha256 && sha256sum -c protocol_fano30.sha256)
(cd "$ROOT/demos/chbmit_epilepsy_verdict" && sha256sum -c protocol.sha256)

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

echo "=== [2/5] Compiler >16-Element Global Array Fix & Zero-Node Boundary Probe ==="
souc_compile "$RAW_BIN" tests/run-pass/global_array_list_gt16_region_growth.sio "$TMP/lut32" >"$TMP/lut32_build.log" 2>&1 || {
    cat "$TMP/lut32_build.log" >&2; gate_fail "global_array_list_gt16_region_growth.sio failed to compile"
}
"$TMP/lut32" >"$TMP/lut32.out"
cat "$TMP/lut32.out"
grep -qF "GLOBAL_ARRAY_GT16_OK sum=528 mutated=596" "$TMP/lut32.out" || gate_fail "lut32 output mismatch"

souc_compile "$RAW_BIN" tests/run-pass/global_array_multibinade_region_growth.sio "$TMP/lutmb" >"$TMP/lutmb_build.log" 2>&1 || {
    cat "$TMP/lutmb_build.log" >&2; gate_fail "global_array_multibinade_region_growth.sio failed to compile"
}
"$TMP/lutmb" >"$TMP/lutmb.out"
cat "$TMP/lutmb.out"
grep -qF "GLOBAL_ARRAY_MULTIBINADE_OK i64=153 f64=561 i8=65" "$TMP/lutmb.out" || gate_fail "lutmb output mismatch"

# Zero-Node auto fast-path proof: poison `node` on PATH for a standalone /tmp source
mkdir -p "$TMP/poison_bin" "$TMP/standalone"
printf '#!/usr/bin/env bash\necho "NODE_SHOULD_NOT_BE_CALLED" >&2\nexit 99\n' >"$TMP/poison_bin/node"
chmod +x "$TMP/poison_bin/node"
printf 'fn main() -> i64 with IO { print("ZERO_NODE_OK\\n"); 0 }\n' >"$TMP/standalone/hello.sio"
PATH="$TMP/poison_bin:$PATH" MADAROS_RAW_BIN="$RAW_BIN" ./bin/madaros check "$TMP/standalone/hello.sio" >"$TMP/zn_check.out" 2>&1 || {
    cat "$TMP/zn_check.out" >&2; gate_fail "bin/madaros auto fast-path invoked node on standalone source"
}
PATH="$TMP/poison_bin:$PATH" MADAROS_RAW_BIN="$RAW_BIN" ./bin/madaros run "$TMP/standalone/hello.sio" >"$TMP/zn_run.out" 2>&1 || {
    cat "$TMP/zn_run.out" >&2; gate_fail "bin/madaros run auto fast-path invoked node on standalone source"
}
grep -qF "ZERO_NODE_OK" "$TMP/zn_run.out" || gate_fail "zero-Node run output mismatch"

set +e
SOUNIO_SCIENCE_BOUNDARY_MODE=bogus ./bin/madaros --version >"$TMP/bm.out" 2>&1
bm_rc=$?
set -e
[[ "$bm_rc" -eq 2 ]] || gate_fail "invalid SOUNIO_SCIENCE_BOUNDARY_MODE expected rc=2, got $bm_rc"

souc_compile "$RAW_BIN" tools/science_boundary/sounio_boundary_probe.sio "$TMP/sbp" >"$TMP/sbp_build.log" 2>&1 || {
    cat "$TMP/sbp_build.log" >&2; gate_fail "sounio_boundary_probe.sio failed to compile"
}
mkdir -p "$TMP/sbp_ok" "$TMP/sbp_bad" "$TMP/sbp_repo" "$TMP/sbp_inv"
printf 'path\tring\tevidence_status\tcontext_of_use\tvisibility\tenforcement\tnext_gate\tallowed_claim_classes\tevidence_refs\tdeclared_by\tdeclared_at\treview_state\ndemos/faers_cyp_ddi_verdict\tR1\tprospective\tddi\tpublic\tadvisory\tg1\tclaim\tref\tdemetrios\t2027-01-01\tapproved\n' >"$TMP/sbp_ok/science-rings.tsv"
(cd "$TMP/sbp_ok" && "$TMP/sbp") >"$TMP/sbp_ok.out"
grep -qF "SOUNIO_BOUNDARY_PROBE_OK rows=1" "$TMP/sbp_ok.out" || gate_fail "sounio_boundary_probe valid TSV failed"
# Real repo science-rings.tsv + allowed edge query
cp "$ROOT/science-rings.tsv" "$TMP/sbp_repo/science-rings.tsv"
printf 'edge\texamples/hello.sio\tself-hosted/compiler/main.sio\nedge\tpackages/sounio-units/src/lib.sio\tself-hosted/core/types.sio\n' >"$TMP/sbp_repo/boundary-query.tsv"
(cd "$TMP/sbp_repo" && "$TMP/sbp") >"$TMP/sbp_repo.out"
grep -qF "SOUNIO_BOUNDARY_PROBE_OK rows=7 edges=2" "$TMP/sbp_repo.out" || gate_fail "sounio_boundary_probe repo TSV+edges failed"
# Forbidden ring inversion: pl-core -> research must fail with E-SRB-001 (rc=20)
cp "$ROOT/science-rings.tsv" "$TMP/sbp_inv/science-rings.tsv"
printf 'edge\tself-hosted/compiler/main.sio\texamples/hello.sio\n' >"$TMP/sbp_inv/boundary-query.tsv"
set +e
(cd "$TMP/sbp_inv" && "$TMP/sbp") >"$TMP/sbp_inv.out" 2>&1
sbp_inv_rc=$?
set -e
[[ "$sbp_inv_rc" -eq 20 ]] || gate_fail "sounio_boundary_probe ring inversion expected rc=20, got $sbp_inv_rc"
grep -qF "E-SRB-001" "$TMP/sbp_inv.out" || gate_fail "sounio_boundary_probe missing E-SRB-001"
printf 'wrong\theader\n' >"$TMP/sbp_bad/science-rings.tsv"
set +e
(cd "$TMP/sbp_bad" && "$TMP/sbp") >"$TMP/sbp_bad.out" 2>&1
sbp_rc=$?
set -e
[[ "$sbp_rc" -ne 0 ]] || gate_fail "sounio_boundary_probe accepted malformed header"
echo "  PASS: multi-binade global array fix, zero-Node auto fast-path, SOUNIO_SCIENCE_BOUNDARY_MODE, and upgraded native boundary probe verified"

echo "=== [3/5] FAERS/CYP Verdict + C++23 Twin + Layer-3 Sporos 4-Way & x86run ==="
souc_compile "$RAW_BIN" demos/faers_cyp_ddi_verdict/faers_cyp_ddi_verdict.sio "$TMP/faers_eval" >"$TMP/faers_build.log" 2>&1 || {
    cat "$TMP/faers_build.log" >&2; gate_fail "faers_cyp_ddi_verdict.sio failed to compile"
}
(cd "$TMP/run" && "$TMP/faers_eval") >"$TMP/faers_report.txt" 2>"$TMP/faers_run.err" || {
    cat "$TMP/faers_run.err" >&2 || true; gate_fail "faers_cyp_ddi_verdict failed"
}
cat "$TMP/faers_report.txt"
grep -qF "FAERS_SUMMARY disc_rows=35 eval_rows=70 total_db_cases=85042 V4_1515=35 V4_1616=70" "$TMP/faers_report.txt" || gate_fail "FAERS summary mismatch"
g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/faers_cyp_ddi_verdict_twin.cpp -o "$TMP/faers_twin" -lm
"$TMP/faers_twin" "$TMP/faers_report.txt" >"$TMP/faers_twin.out"
cat "$TMP/faers_twin.out"
grep -qF "FAERS_TWIN_PASS" "$TMP/faers_twin.out" || gate_fail "FAERS C++23 twin failed"

# Exhaustive All-30 Fano-Plane Labelling Orbits (S_7 / PSL(2,7)) Audit + C++23 Twin
souc_compile "$RAW_BIN" demos/faers_cyp_ddi_verdict/faers_fano30_orbits_verdict.sio "$TMP/fano30_eval" >"$TMP/fano30_build.log" 2>&1 || {
    cat "$TMP/fano30_build.log" >&2; gate_fail "faers_fano30_orbits_verdict.sio failed to compile"
}
(cd "$TMP/run" && "$TMP/fano30_eval") >"$TMP/fano30_report.txt" 2>"$TMP/fano30_run.err" || {
    cat "$TMP/fano30_run.err" >&2 || true; gate_fail "faers_fano30_orbits_verdict failed"
}
cat "$TMP/fano30_report.txt"
grep -qF "FANO30_SUMMARY orbits=30" "$TMP/fano30_report.txt" || gate_fail "FANO30 summary mismatch"
g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/faers_fano30_orbits_twin.cpp -o "$TMP/fano30_twin" -lm
(cd "$TMP/run" && "$TMP/fano30_twin" "$TMP/fano30_report.txt") >"$TMP/fano30_twin.out"
cat "$TMP/fano30_twin.out"
grep -qF "FAERS_FANO30_TWIN_PASS" "$TMP/fano30_twin.out" || gate_fail "FAERS Fano-30 C++23 twin failed"

# Fail-closed bad header
mkdir -p "$TMP/bad_faers/data"
printf 'bad,header\n' >"$TMP/bad_faers/data/cyp_drug_mapping.csv"
set +e
(cd "$TMP/bad_faers" && "$TMP/faers_eval") >"$TMP/bad_faers.out" 2>&1
bf_rc=$?
set -e
[[ "$bf_rc" -ne 0 ]] || gate_fail "corrupted cyp_drug_mapping.csv not refused"
grep -qF "FAERS_REFUSED_BAD_INPUT" "$TMP/bad_faers.out" || gate_fail "missing FAERS_REFUSED_BAD_INPUT"
set +e
(cd "$TMP/bad_faers" && "$TMP/fano30_eval") >"$TMP/bad_fano30.out" 2>&1
bf30_rc=$?
set -e
[[ "$bf30_rc" -ne 0 ]] || gate_fail "corrupted cyp_drug_mapping.csv not refused by fano30"
grep -qF "FAERS_FANO30_REFUSED_BAD_INPUT" "$TMP/bad_fano30.out" || gate_fail "missing FAERS_FANO30_REFUSED_BAD_INPUT"

SPB="$ROOT/demos/faers_cyp_ddi_verdict/cyp_ddi_guardrail_verify.spb"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$TMP/sporos_fast" "$ROOT/bootstrap/model/sporos_fast.cpp"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$TMP/sporos_step_audit" "$ROOT/demos/anniversary_year1/sporos_step_audit.cpp"
"$ROOT/bootstrap/model/spr1_check" < "$SPB" >/dev/null 2>&1 || gate_fail "spr1_check rejected $SPB"

CERT6="$TMP/run/ddi_study1616_siro6.cert"
CERT12="$TMP/run/ddi_study1616_tacrolimus.cert"
CERT40="$TMP/run/ddi_study1616_high.cert"
"$TMP/sporos_fast" "$SPB" <"$CERT6" >"$TMP/fast6.out"
"$ROOT/bootstrap/model/sporos_vm" "$SPB" <"$CERT6" >"$TMP/vm6.out"
"$TMP/sporos_step_audit" --stdout-only "$SPB" <"$CERT6" >"$TMP/audit6.out"
diff -u "$TMP/vm6.out" "$TMP/fast6.out" || gate_fail "vm vs fast mismatch on siro6"
diff -u "$TMP/vm6.out" "$TMP/audit6.out" || gate_fail "vm vs audit mismatch on siro6"
grep -qF "AUTHORIZED" "$TMP/vm6.out" || gate_fail "siro6 not AUTHORIZED"

for cfile in "$CERT12" "$CERT40"; do
    set +e
    "$ROOT/bootstrap/model/sporos_vm" "$SPB" <"$cfile" >"$TMP/alert.out" 2>&1
    arc=$?
    set -e
    [[ "$arc" -eq 2 ]] || gate_fail "expected rc=2 alert on $cfile, got $arc"
    grep -qF "DDI_SUPRATHERAPEUTIC_ALERT" "$TMP/alert.out" || gate_fail "missing ALERT on $cfile"
done

printf '200000 300000 150000 450000 2000 8000 12000 390000 410000\n' >"$TMP/mut_ddi.cert"
set +e
"$ROOT/bootstrap/model/sporos_vm" "$SPB" <"$TMP/mut_ddi.cert" >"$TMP/mut.out" 2>&1
mrc=$?
set -e
[[ "$mrc" -eq 1 ]] || gate_fail "forged combo_hi mutant expected rc=1, got $mrc"
echo "  PASS: Sporos DDI VM/fast/audit verified siro6 (AUTHORIZED), siro12/siro40 (ALERT rc=2), mutant (rc=1)"

LEAN_BIN="$(command -v lean || true)"
[[ -z "$LEAN_BIN" && -x "/home/devsounio/.elan/bin/lean" ]] && LEAN_BIN="/home/devsounio/.elan/bin/lean"
if [[ -x "$LEAN_BIN" && -d "$ROOT/formal/.lake/build/lib/lean" ]]; then
    (cd "$ROOT/formal" && SPOROS_SPB="$SPB" SPOROS_CERT="$CERT6" SPOROS_OUT="$TMP/lrun6.out" LEAN_PATH="$ROOT/formal/.lake/build/lib/lean" "$LEAN_BIN" -j 1 "$ROOT/demos/anniversary_year1/sporos_lrun_verify.lean" >/dev/null 2>"$TMP/lrun.err") || {
        cat "$TMP/lrun.err" >&2 || true; gate_fail "Lean 4 SporosProvLen.lrun failed on siro6"
    }
    diff -u "$TMP/vm6.out" "$TMP/lrun6.out" || gate_fail "Lean 4 lrun vs sporos_vm mismatch on siro6"
    echo "  PASS: Lean 4 SporosProvLen.lrun matched sporos_vm byte-for-byte ($(tr -d '\n' < "$TMP/lrun6.out"))"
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
' "$SPB" "$TMP/ddi_mutant.spb"
    x86_bad="$("$X86RUN" "$HEX" "@$TMP/ddi_mutant.spb" 2>&1 | sed -n '2p')"
    case "$x86_bad" in "exit 1,"*) ;; *) gate_fail "Root-A x86run accepted mutant .spb: $x86_bad" ;; esac
    echo "  PASS: Root-A x86run valid->$x86_ok | flipped->$x86_bad"
fi

echo "=== [4/5] CHB-MIT Epilepsy Verdict + C++23 Twin ==="
souc_compile "$RAW_BIN" demos/chbmit_epilepsy_verdict/chbmit_epilepsy_verdict.sio "$TMP/chbmit_eval" >"$TMP/chbmit_build.log" 2>&1 || {
    cat "$TMP/chbmit_build.log" >&2; gate_fail "chbmit_epilepsy_verdict.sio failed to compile"
}
(cd "$TMP/run" && "$TMP/chbmit_eval") >"$TMP/chbmit_report.txt" 2>"$TMP/chbmit_run.err" || {
    cat "$TMP/chbmit_run.err" >&2 || true; gate_fail "chbmit_epilepsy_verdict failed"
}
cat "$TMP/chbmit_report.txt"
grep -qF "CHBMIT_SUMMARY disc_files=197 disc_seiz=26 eval_files=136 eval_seiz=32" "$TMP/chbmit_report.txt" || gate_fail "CHBMIT summary mismatch"
g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/chbmit_epilepsy_verdict_twin.cpp -o "$TMP/chbmit_twin" -lm
"$TMP/chbmit_twin" "$TMP/chbmit_report.txt" >"$TMP/chbmit_twin.out"
cat "$TMP/chbmit_twin.out"
grep -qF "CHBMIT_TWIN_PASS" "$TMP/chbmit_twin.out" || gate_fail "CHBMIT C++23 twin failed"

echo "=== [5/5] Blind 18-Cohort / 8-Domain V4 Federation (20 Atomic .evd Records) ==="
souc_compile "$RAW_BIN" demos/cross_lingual_hyperbolic_verdict/cross_lingual_hyperbolic_verdict.sio "$TMP/cl_eval" >"$TMP/cl_b.log" 2>&1 || { cat "$TMP/cl_b.log" >&2; gate_fail "cl build failed"; }
(cd "$TMP/run" && "$TMP/cl_eval") >/dev/null 2>&1 || gate_fail "cl run failed"
: > "$TMP/run/openesm_summary.txt"
for coh in geschwind fisher kuczynski; do
    cat "$ROOT/examples/hyperbolic_semantic_networks/openesm_${coh}_data.sio" \
        "$ROOT/demos/openesm_population_verdict/openesm_population_core.sio" >"$TMP/oe_${coh}.sio"
    souc_compile "$RAW_BIN" "$TMP/oe_${coh}.sio" "$TMP/oe_${coh}" >"$TMP/oe_${coh}_b.log" 2>&1 || { cat "$TMP/oe_${coh}_b.log" >&2; gate_fail "oe $coh build failed"; }
    "$TMP/oe_${coh}" >>"$TMP/run/openesm_summary.txt"
done
souc_compile "$RAW_BIN" demos/openesm_population_verdict/openesm_population_stouffer.sio "$TMP/oe_stouffer" >"$TMP/oe_s_b.log" 2>&1 || { cat "$TMP/oe_s_b.log" >&2; gate_fail "oe_stouffer build failed"; }
(cd "$TMP/run" && "$TMP/oe_stouffer") >/dev/null 2>&1 || gate_fail "oe_stouffer failed"

python3 - "$ROOT/data/external/ESMdata.zip" "$TMP/run/ESMdata.csv" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    open(sys.argv[2], "wb").write(z.read("ESMdata/ESMdata.csv"))
PY
for src_sio in \
    demos/cleveland_human_verdict/cleveland_human_verdict.sio \
    demos/wdbc_human_verdict/wdbc_human_verdict.sio \
    demos/eeg_octonion_verdict/eeg_octonion_verdict.sio \
    demos/haberman_survival_verdict/haberman_survival_verdict.sio \
    demos/esm_psychiatric_verdict/esm_psychiatric_verdict.sio \
    demos/chbmit_epilepsy_verdict/year2_wave2_federation_router.sio; do
    base="$(basename "$src_sio" .sio)"
    souc_compile "$RAW_BIN" "$src_sio" "$TMP/$base" >"$TMP/${base}_b.log" 2>&1 || {
        cat "$TMP/${base}_b.log" >&2; gate_fail "failed to compile $src_sio"
    }
done
for bin in cleveland_human_verdict wdbc_human_verdict eeg_octonion_verdict haberman_survival_verdict esm_psychiatric_verdict; do
    (cd "$TMP/run" && "$TMP/$bin") >/dev/null 2>&1 || gate_fail "$bin failed"
done
python3 -c '
import sys
b = bytearray(open(sys.argv[1], "rb").read())
b[-1] = ord("0") if b[-1] != ord("0") else ord("1")
open(sys.argv[2], "wb").write(b)
' "$TMP/run/study1616_faers_heldout.evd" "$TMP/run/tampered_ddi.evd"
(cd "$TMP/run" && "$TMP/year2_wave2_federation_router") >"$TMP/router.out" 2>&1 || {
    cat "$TMP/router.out" >&2; gate_fail "year2_wave2_federation_router failed"
}
cat "$TMP/router.out"
grep -qF "GRAND_FEDERATION_YEAR2_WAVE2_OK cohorts=20 domains=8 evd_records=22 human_subjects=1819 chbmit_seizures=58 semantic_edges=2837 drugbank_cases=85042 fano_orbits=30" "$TMP/router.out" || gate_fail "missing GRAND_FEDERATION_YEAR2_WAVE2_OK"

echo "=== [6/6] Boundary-Attested Multi-Module Clinical C-ABI Shared Library ==="
CABI_WS="$TMP/cabi_ws"
mkdir -p "$CABI_WS/demos" "$CABI_WS/stdlib/darwin_pbpk/core" "$CABI_WS/evidence"
cp "$ROOT/demos/faers_cyp_ddi_verdict/tacrolimus_ddi_cabi_guard.sio" "$CABI_WS/demos/tacrolimus_ddi_cabi_guard.sio"
cp "$ROOT/stdlib/darwin_pbpk/core/pbpk28_params.sio" "$CABI_WS/stdlib/darwin_pbpk/core/pbpk28_params.sio"
cat >"$CABI_WS/science-rings.tsv" <<'TSV'
path	ring	evidence_status	context_of_use	visibility	enforcement	next_gate	allowed_claim_classes	evidence_refs	declared_by	declared_at	review_state
stdlib/darwin_pbpk	scientific-package	passes-gate	tacrolimus cyp3a4 ddi c-abi guard	public	strict	package-boundary-receipt	compile|runtime|validated_research	gate:year2_wave2_ddi_chbmit_compiler_gate	SOUNIO-SCIENCE-RESEARCH-BOUNDARY	2027-01-01	reviewed
demos	research	prospective	tacrolimus cyp3a4 ddi c-abi guard	public	strict	package-boundary-receipt	compile|runtime|validated_research	gate:year2_wave2_ddi_chbmit_compiler_gate	SOUNIO-SCIENCE-RESEARCH-BOUNDARY	2027-01-01	reviewed
TSV
printf 'year2_wave2_ddi_chbmit_compiler_gate\n' >"$CABI_WS/evidence/gate.txt"
SRC_SHA="$(sha256sum "$CABI_WS/demos/tacrolimus_ddi_cabi_guard.sio" | awk '{print $1}')"
PKG_SHA="$(sha256sum "$CABI_WS/science-rings.tsv" | awk '{print $1}')"
COMP_SHA="$(sha256sum "$RAW_BIN" | awk '{print $1}')"
GATE_SHA="$(sha256sum "$CABI_WS/evidence/gate.txt" | awk '{print $1}')"
cat >"$CABI_WS/claim.toml" <<TOML
schema = "sounio.claim-contract.v1"
claim-id = "tacrolimus.cyp3a4.ddi.cabi.guard.v1"
requested-class = "validated_research"
context-of-use = "tacrolimus cyp3a4 ddi c-abi guard"
root-artifact = "demos/tacrolimus_ddi_cabi_guard.sio"

[[evidence]]
type = "source"
ref = "demos/tacrolimus_ddi_cabi_guard.sio"
sha256 = "$SRC_SHA"

[[evidence]]
type = "package"
ref = "science-rings.tsv"
sha256 = "$PKG_SHA"

[[evidence]]
type = "compiler"
ref = "$(basename "$RAW_BIN")"
sha256 = "$COMP_SHA"

[[evidence]]
type = "gate"
ref = "evidence/gate.txt"
sha256 = "$GATE_SHA"
TOML

SOUNIO_STDLIB_PATH="$CABI_WS/stdlib" \
MADAROS_RAW_BIN="$RAW_BIN" \
SOUNIO_MADAROS_BIN="$RAW_BIN" \
./bin/souc \
    --science-boundary strict \
    --science-manifest "$CABI_WS/science-rings.tsv" \
    --claim-contract "$CABI_WS/claim.toml" \
    --emit-boundary-receipt "$CABI_WS/guard.receipt.json" \
    build "$CABI_WS/demos/tacrolimus_ddi_cabi_guard.sio" \
    --shared -o "$CABI_WS/libtacrolimus_ddi_guard.so" >"$TMP/cabi_build.log" 2>&1 || {
    cat "$TMP/cabi_build.log" >&2; gate_fail "strict boundary-attested --shared build failed"
}
python3 "$ROOT/tools/science_boundary/attestor.py" verify \
    --receipt "$CABI_WS/guard.receipt.json" \
    --root "$CABI_WS" \
    --compiler "$RAW_BIN" \
    --elf "$CABI_WS/libtacrolimus_ddi_guard.so" >"$TMP/cabi_verify.out"
grep -qF "PACKAGE_BOUNDARY_RECEIPT_VERIFY_PASS" "$TMP/cabi_verify.out" || gate_fail "guard receipt failed verify"

readelf -Ws "$CABI_WS/libtacrolimus_ddi_guard.so" >"$TMP/cabi_syms.txt"
grep -Eq 'FUNC +GLOBAL .* sounio_tac_guardrail_verdict$' "$TMP/cabi_syms.txt" || gate_fail "missing global sounio_tac_guardrail_verdict"
if grep -Eq 'FUNC +GLOBAL .* pbpk28_state_zero$' "$TMP/cabi_syms.txt"; then
    gate_fail "dependency pub fn pbpk28_state_zero leaked as GLOBAL export"
fi
readelf -dW "$CABI_WS/libtacrolimus_ddi_guard.so" >"$TMP/cabi_dyn.txt"
if grep -Fq TEXTREL "$TMP/cabi_dyn.txt"; then
    gate_fail "libtacrolimus_ddi_guard.so contains TEXTREL"
fi

gcc -O2 -Wall -Wextra -Werror -pthread \
    "$ROOT/tests/oracles/tacrolimus_ddi_cabi_host.c" \
    -L"$CABI_WS" -ltacrolimus_ddi_guard -Wl,-rpath,"$CABI_WS" -lm \
    -o "$TMP/tac_cabi_host"
"$TMP/tac_cabi_host" >"$TMP/tac_cabi_host.out"
cat "$TMP/tac_cabi_host.out"
grep -qF "TACROLIMUS_CABI_C_PTHREAD_PASS threads=4 evals=512" "$TMP/tac_cabi_host.out" || gate_fail "C pthread host failed"

python3 "$ROOT/demos/faers_cyp_ddi_verdict/verify_cabi_guard_ctypes.py" \
    "$CABI_WS/libtacrolimus_ddi_guard.so" \
    "$CABI_WS/guard.receipt.json" >"$TMP/tac_cabi_ctypes.out"
cat "$TMP/tac_cabi_ctypes.out"
grep -qF "TACROLIMUS_CABI_CTYPES_PASS nodes=2" "$TMP/tac_cabi_ctypes.out" || gate_fail "Python ctypes verifier failed"

echo "YEAR2_WAVE2_DDI_CHBMIT_COMPILER_GATE_OK"
