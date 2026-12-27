#!/usr/bin/env bash
# ADR-049 Gate: Epistemic Silicon Triad — 250MHz-Targeted 4-Phase LUTRAM Kulisch136Acc + TMR,
# O(1) Reversible Counterfactual Unaccumulation, and --emit-lean-cert (E415..E420)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
. "${SCRIPT_DIR}/../lib/classify_compile.sh"
gate_name "adr049_epistemic_silicon_triad_gate"

REQUIRE_PASS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --require-pass) REQUIRE_PASS=1; shift ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-${REPO_ROOT}/stdlib}"
unset SOUNIO_NV2_HANDLE_LOG2 MADAROS_STACK_KB || true

if [[ -z "${MADAROS_RAW_BIN:-}" && -x "${REPO_ROOT}/artifacts/self-hosted/madaros" ]]; then
  export MADAROS_RAW_BIN="${REPO_ROOT}/artifacts/self-hosted/madaros"
fi

if [[ ! -x "${REPO_ROOT}/bin/souc" ]]; then
  if [[ "${REQUIRE_PASS}" -eq 1 ]]; then gate_fail "bin/souc not executable"; fi
  gate_skip "bin/souc not executable"
fi

if [[ -z "${MADAROS_RAW_BIN:-}" && -z "${SOUNIO_MADAROS_BIN:-}" && ! -x "${REPO_ROOT}/bin/madaros-linux-x86_64" && ! -x "${REPO_ROOT}/artifacts/self-hosted/madaros" ]]; then
  if [[ "${REQUIRE_PASS}" -eq 1 ]]; then gate_fail "no Madaros compiler binary available (--require-pass set)"; fi
  gate_skip "no Madaros compiler binary available"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# 1. Negative cases E415..E419 (checker + native compile + fpga-u250)
NEG_CASES=(
  "tests/compile-fail/adr049_e415_epistemic_silicon_rounded_or_unprotected.sio|E415"
  "tests/compile-fail/adr049_e416_epistemic_silicon_erased_syndrome.sio|E416"
  "tests/compile-fail/adr049_e417_epistemic_silicon_unguarded_extract.sio|E417"
  "tests/compile-fail/adr049_e418_unadd_rounded_or_sealed.sio|E418"
  "tests/compile-fail/adr049_e419_unadd_unguarded_nonfinite.sio|E419"
)

neg_count=0
for spec in "${NEG_CASES[@]}"; do
  src="${spec%%|*}"
  code="${spec##*|}"
  [[ -r "${src}" ]] || gate_fail "missing compile-fail fixture: ${src}"
  base="$(basename "${src}" .sio)"

  log_chk="${TMP}/${base}.check.log"
  sounio_capture_rc RC_CHK "${log_chk}" -- ./bin/souc check "${src}"
  sounio_expect_refusal "${RC_CHK}" "${log_chk}" "${code}" \
    || gate_fail "expected ${code} refusal from souc check on ${src} (rc=${RC_CHK}, $(sounio_refusal_reason))"

  neg_elf="${TMP}/${base}.elf"
  log_cmp="${TMP}/${base}.compile.log"
  sounio_capture_rc RC_CMP "${log_cmp}" -- ./bin/souc compile "${src}" -o "${neg_elf}"
  sounio_expect_failed_exit "${RC_CMP}" "${log_cmp}" \
    || gate_fail "expected failed exit from souc compile on ${src} (rc=${RC_CMP})"
  [[ -s "${neg_elf}" ]] && gate_fail "failed ADR-049 contract left ELF binary behind: ${neg_elf}"

  if [[ "${code}" == "E415" || "${code}" == "E416" || "${code}" == "E417" ]]; then
    hls_neg="${TMP}/${base}.cpp"
    log_fpga="${TMP}/${base}.fpga.log"
    sounio_capture_rc RC_FPGA "${log_fpga}" -- ./bin/souc compile "${src}" -t fpga-u250 -o "${hls_neg}"
    sounio_expect_failed_exit "${RC_FPGA}" "${log_fpga}" \
      || gate_fail "expected failed exit from souc compile -t fpga-u250 on ${src} (rc=${RC_FPGA})"
    [[ -s "${hls_neg}" ]] && gate_fail "failed ADR-049 contract left HLS output behind: ${hls_neg}"
  fi

  neg_count=$((neg_count + 1))
done

# E420: --emit-lean-cert without spatial/epistemic contract fails closed with zero partial cert file
e420_src="tests/compile-fail/adr049_e420_lean_cert_without_contract.sio"
e420_elf="${TMP}/e420.elf"
e420_cert="${TMP}/e420_cert.lean"
e420_log="${TMP}/e420.log"
sounio_capture_rc RC_E420 "${e420_log}" -- ./bin/madaros build "${e420_src}" -o "${e420_elf}" --emit-lean-cert "${e420_cert}"
[[ "${RC_E420}" -ne 0 ]] || gate_fail "expected E420 failure for --emit-lean-cert on unannotated source"
grep -q "E420" "${e420_log}" || { cat "${e420_log}" >&2; gate_fail "missing E420 diagnostic"; }
[[ -e "${e420_cert}" ]] && gate_fail "E420 failure left partial Lean cert file behind: ${e420_cert}"
[[ -e "${e420_elf}" ]] && gate_fail "E420 failure left partial ELF binary behind: ${e420_elf}"
neg_count=$((neg_count + 1))
echo "ADR049_NEG_PASS count=${neg_count}"

# 2. Positive 1: End-to-end Triad witness (Kulisch136 TMR + Knowledge<f64> + O(1) Reversible Unadd)
triad_elf="${TMP}/adr049_epistemic_silicon_triad.elf"
./bin/souc compile tests/run-pass/adr049_epistemic_silicon_triad.sio -o "${triad_elf}" > "${TMP}/triad_compile.log" 2>&1 \
  || { cat "${TMP}/triad_compile.log" >&2; gate_fail "failed to compile adr049_epistemic_silicon_triad.sio"; }
chmod +x "${triad_elf}"
"${triad_elf}" > "${TMP}/triad_run.log" 2>&1 \
  || { cat "${TMP}/triad_run.log" >&2; gate_fail "adr049_epistemic_silicon_triad.elf failed"; }
grep -q "ADR049_EPISTEMIC_SILICON_TRIAD_PASS" "${TMP}/triad_run.log" \
  || { cat "${TMP}/triad_run.log" >&2; gate_fail "missing ADR049_EPISTEMIC_SILICON_TRIAD_PASS"; }

# 3. Positive 2: Dual CPU + HLS C++ + Standalone Lean 4 Certificate on U250 FPGA kernel
krnl_sio="examples/fpga/adr049_epistemic_kulisch136_tmr_u250.sio"
krnl_elf="${TMP}/adr049_epistemic_kulisch136_tmr_u250.elf"
./bin/souc compile "${krnl_sio}" -o "${krnl_elf}" > "${TMP}/krnl_elf.log" 2>&1 \
  || { cat "${TMP}/krnl_elf.log" >&2; gate_fail "failed native compile of ${krnl_sio}"; }
chmod +x "${krnl_elf}"
"${krnl_elf}" > "${TMP}/krnl_run.log" 2>&1 \
  || { cat "${TMP}/krnl_run.log" >&2; gate_fail "${krnl_sio} native run failed"; }
grep -q "ADR049_EPISTEMIC_KULISCH136_U250_SELFTEST_PASS" "${TMP}/krnl_run.log" \
  || gate_fail "missing ADR049_EPISTEMIC_KULISCH136_U250_SELFTEST_PASS"

krnl_cpp="${TMP}/krnl_epistemic_kulisch136_tmr_u250.cpp"
krnl_cert="${TMP}/krnl_epistemic_kulisch136_tmr_u250_cert.lean"
./bin/madaros build "${krnl_sio}" -t fpga-u250 -o "${krnl_cpp}" --emit-lean-cert "${krnl_cert}" > "${TMP}/krnl_hls.log" 2>&1 \
  || { cat "${TMP}/krnl_hls.log" >&2; gate_fail "madaros build -t fpga-u250 --emit-lean-cert failed"; }
grep -q "SIO_FPGA_EMIT_OK" "${TMP}/krnl_hls.log" || gate_fail "missing SIO_FPGA_EMIT_OK"
grep -q "SIO_LEAN_CERT_OK" "${TMP}/krnl_hls.log" || gate_fail "missing SIO_LEAN_CERT_OK"
grep -q "bank\[4\]\[8\]\[18\]" "${krnl_cpp}" || gate_fail "HLS C++ missing 4-phase x 8-bank LUTRAM bank[4][8][18]"
grep -q "DEPENDENCE" "${krnl_cpp}" || gate_fail "HLS C++ missing DEPENDENCE pragma"
grep -q "distance=4" "${krnl_cpp}" || gate_fail "HLS C++ missing inter distance=4 pragma"
grep -q "FUNCTION_INSTANTIATE" "${krnl_cpp}" || gate_fail "HLS C++ missing FUNCTION_INSTANTIATE"
grep -q "kulisch136_tmr_vote_syndrome" "${krnl_cpp}" || gate_fail "HLS C++ missing kulisch136_tmr_vote_syndrome"
grep -q 'extern "C" void krnl_epistemic_kulisch136_tmr_u250' "${krnl_cpp}" || gate_fail "HLS C++ missing kernel entrypoint"

[[ -s "${krnl_cert}" ]] || gate_fail "missing emitted Lean 4 certificate ${krnl_cert}"
if grep -vF 'Zero custom axioms, zero sorry, zero native_decide.' "${krnl_cert}" | grep -qE '\b(axiom|sorry|native_decide|Lean\.ofReduceBool)\b'; then
  cat "${krnl_cert}" >&2
  gate_fail "emitted Lean 4 certificate contains axiom/sorry/native_decide!"
fi
if command -v lake >/dev/null 2>&1; then
  (cd formal && lake env lean "${krnl_cert}") > "${TMP}/cert_lean.log" 2>&1 \
    || { cat "${TMP}/cert_lean.log" >&2; gate_fail "lake env lean failed on emitted certificate ${krnl_cert}"; }
  echo "ADR049_LEAN_CERT_VERIFIED ${krnl_cert}"
fi

# 4. Positive 3: Host C++17 simulation of emitted HLS C++ kernel across all edge cases
CXX_BIN="${CXX:-}"
if [[ -z "${CXX_BIN}" ]]; then
  if command -v g++ >/dev/null 2>&1; then CXX_BIN="g++";
  elif command -v clang++ >/dev/null 2>&1; then CXX_BIN="clang++";
  fi
fi
[[ -n "${CXX_BIN}" ]] || gate_fail "no C++ compiler found"

cat > "${TMP}/tb_adr049.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>

extern "C" void krnl_epistemic_kulisch136_tmr_u250(
    int64_t *xs, int64_t *ys, int64_t *op_signs,
    int64_t *fl0, int64_t *fx0,
    int64_t *fl1, int64_t *fx1,
    int64_t *fl2, int64_t *fx2,
    int64_t *out_pkt, int64_t n);

int main() {
    static int64_t xs[2048], ys[2048], ops[2048];
    static int64_t fl0[2048], fx0[2048], fl1[2048], fx1[2048], fl2[2048], fx2[2048];
    int64_t pkt[5] = {};
    auto reset_faults = [&](int n) {
        for (int i = 0; i < n; ++i) {
            ops[i] = 1;
            fl0[i] = -1; fx0[i] = 0;
            fl1[i] = -1; fx1[i] = 0;
            fl2[i] = -1; fx2[i] = 0;
        }
    };

    const int64_t p2_500 = 6858982232485265408LL;
    const int64_t p2_m537 = 2188749418902061056LL;
    const int64_t p3_m537 = 2195504818343116800LL;
    const int64_t pos_1p0 = 4607182418800017408LL;
    const int64_t neg_1p0 = -4616189618054758400LL;
    const int64_t pos_3p0 = 4613937818241073152LL;
    const int64_t p2_m52 = 4372995238176751616LL;

    // Case 1: Clean 624-order forward + O(1) reversible unadd (op_signs=-1)
    reset_faults(4);
    xs[0] = p2_500; ys[0] = p2_500; ops[0] = 1;
    xs[1] = p3_m537; ys[1] = p2_m537; ops[1] = 1;
    xs[2] = p2_500; ys[2] = p2_500; ops[2] = -1;
    krnl_epistemic_kulisch136_tmr_u250(xs, ys, ops, fl0, fx0, fl1, fx1, fl2, fx2, pkt, 3);
    if (pkt[0] != 3 || pkt[1] != 0 || pkt[2] != 0) {
        std::printf("HLS_ADR049_FAIL c1 v=%lld syn=%lld st=%lld\n", (long long)pkt[0], (long long)pkt[1], (long long)pkt[2]);
        return 1;
    }

    // Case 2: Multi-limb Single-Lane SEU on Lane 1 -> 0-ULP preserved + nonzero syndrome
    fl1[1] = 44; fx1[1] = 0x123456LL;
    fl1[2] = 75; fx1[2] = 0xFEDCLL;
    krnl_epistemic_kulisch136_tmr_u250(xs, ys, ops, fl0, fx0, fl1, fx1, fl2, fx2, pkt, 3);
    if (pkt[0] != 3 || pkt[1] == 0 || pkt[2] != 1 || pkt[4] != 2) {
        std::printf("HLS_ADR049_FAIL c2 v=%lld syn=%lld st=%lld mask=%lld\n",
                    (long long)pkt[0], (long long)pkt[1], (long long)pkt[2], (long long)pkt[4]);
        return 2;
    }

    // Case 3: 3-way Split-Brain -> status=2 fail-closed refusal
    fl0[1] = 44; fx0[1] = 0x111LL;
    fl2[1] = 44; fx2[1] = 0x999LL;
    krnl_epistemic_kulisch136_tmr_u250(xs, ys, ops, fl0, fx0, fl1, fx1, fl2, fx2, pkt, 3);
    if (pkt[2] != 2 || pkt[4] != 7 || pkt[1] == 0) {
        std::printf("HLS_ADR049_FAIL c3 st=%lld mask=%lld\n", (long long)pkt[2], (long long)pkt[4]);
        return 3;
    }

    // Case 4: Negative carry boundary + Inf*0 qNaN check
    reset_faults(4);
    xs[0] = neg_1p0; ys[0] = p2_m52;
    xs[1] = pos_1p0; ys[1] = p2_m52;
    xs[2] = pos_3p0; ys[2] = pos_1p0;
    krnl_epistemic_kulisch136_tmr_u250(xs, ys, ops, fl0, fx0, fl1, fx1, fl2, fx2, pkt, 3);
    if (pkt[0] != pos_3p0 || pkt[2] != 0) return 4;

    xs[0] = static_cast<int64_t>(0x7FF0000000000000ULL); ys[0] = 0;
    xs[1] = pos_1p0; ys[1] = pos_1p0;
    krnl_epistemic_kulisch136_tmr_u250(xs, ys, ops, fl0, fx0, fl1, fx1, fl2, fx2, pkt, 2);
    if (static_cast<uint64_t>(pkt[0]) != 0x7FF8000000000000ULL || pkt[2] != 0) return 5;

    std::printf("HLS_ADR049_SIM_OK cases=5\n");
    return 0;
}
EOF
"${CXX_BIN}" -std=c++17 -O2 -o "${TMP}/tb_adr049" "${TMP}/tb_adr049.cpp" "${krnl_cpp}" \
  || gate_fail "host ${CXX_BIN} failed to compile emitted ADR-049 HLS C++"
"${TMP}/tb_adr049" > "${TMP}/tb_adr049.log" 2>&1 \
  || { cat "${TMP}/tb_adr049.log" >&2; gate_fail "ADR-049 HLS C++ host simulation mismatch"; }
grep -q "HLS_ADR049_SIM_OK" "${TMP}/tb_adr049.log" || gate_fail "missing HLS_ADR049_SIM_OK"

gate_pass "adr049_epistemic_silicon_triad_gate"
