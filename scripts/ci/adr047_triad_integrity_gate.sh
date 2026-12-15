#!/usr/bin/env bash
# ADR-047 Gate: Unified Multi-Silicon Integrity Triad
# (`@finite_epistemic`, 72-limb `KulischF64Acc`, Hurwitz-Degen-Moufang, `@fault_tolerant(tmr, domain = datapath)`, `E403..E408`)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
. "${SCRIPT_DIR}/../lib/classify_compile.sh"
gate_name "adr047_triad_integrity_gate"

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
  if [[ "${REQUIRE_PASS}" -eq 1 ]]; then
    gate_fail "bin/souc not executable"
  fi
  gate_skip "bin/souc not executable"
fi

if [[ -z "${MADAROS_RAW_BIN:-}" && -z "${SOUNIO_MADAROS_BIN:-}" && ! -x "${REPO_ROOT}/bin/madaros-linux-x86_64" && ! -x "${REPO_ROOT}/artifacts/self-hosted/madaros" ]]; then
  if [[ "${REQUIRE_PASS}" -eq 1 ]]; then
    gate_fail "no Madaros compiler binary available (--require-pass set)"
  fi
  gate_skip "no Madaros compiler binary available"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

NEG_CASES=(
  "tests/compile-fail/adr047_e403_finite_epistemic_fail_open_gt.sio|E403"
  "tests/compile-fail/adr047_e404_finite_epistemic_nonfinite_unc.sio|E404"
  "tests/compile-fail/adr047_e405_sedenion_norm_multiplicative_refused.sio|E405"
  "tests/compile-fail/adr047_e406_sedenion_moufang_certified_refused.sio|E406"
  "tests/compile-fail/adr047_e407_tmr_full_chip_domain_refused.sio|E407"
  "tests/compile-fail/adr047_e408_tmr_collapsed_voter_refused.sio|E408"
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
  [[ -s "${neg_elf}" ]] && gate_fail "failed ADR-047 contract left ELF binary behind: ${neg_elf}"

  if [[ "${code}" == "E407" || "${code}" == "E408" ]]; then
    hls_neg="${TMP}/${base}.cpp"
    log_fpga="${TMP}/${base}.fpga.log"
    sounio_capture_rc RC_FPGA "${log_fpga}" -- ./bin/souc compile "${src}" -t fpga-u250 -o "${hls_neg}"
    sounio_expect_failed_exit "${RC_FPGA}" "${log_fpga}" \
      || gate_fail "expected failed exit from souc compile -t fpga-u250 on ${src} (rc=${RC_FPGA})"
    [[ -s "${hls_neg}" ]] && gate_fail "failed ADR-047 contract left HLS output behind: ${hls_neg}"
  fi

  neg_count=$((neg_count + 1))
done
echo "ADR047_NEG_PASS count=${neg_count}"

# Positive 1: End-to-end Triad witness (KulischF64Acc + Moufang/Degen + Datapath TMR)
triad_elf="${TMP}/adr047_triad_integrity.elf"
./bin/souc compile tests/run-pass/adr047_triad_integrity.sio -o "${triad_elf}" > "${TMP}/triad_compile.log" 2>&1 \
  || { cat "${TMP}/triad_compile.log" >&2; gate_fail "failed to compile adr047_triad_integrity.sio"; }
chmod +x "${triad_elf}"
"${triad_elf}" > "${TMP}/triad_run.log" 2>&1 \
  || { cat "${TMP}/triad_run.log" >&2; gate_fail "adr047_triad_integrity.elf failed"; }
grep -q "ADR047_TRIAD_INTEGRITY_PASS" "${TMP}/triad_run.log" \
  || { cat "${TMP}/triad_run.log" >&2; gate_fail "missing ADR047_TRIAD_INTEGRITY_PASS"; }

# Positive 2: Dual CPU + HLS emission on KulischF64 FPGA kernel
kf64_elf="${TMP}/adr047_kulisch_f64_u250.elf"
./bin/souc compile examples/fpga/adr047_kulisch_f64_u250.sio -o "${kf64_elf}" > "${TMP}/kf64_elf.log" 2>&1 \
  || { cat "${TMP}/kf64_elf.log" >&2; gate_fail "failed native compile of adr047_kulisch_f64_u250.sio"; }
chmod +x "${kf64_elf}"
"${kf64_elf}" > "${TMP}/kf64_run.log" 2>&1 \
  || { cat "${TMP}/kf64_run.log" >&2; gate_fail "adr047_kulisch_f64_u250 native run failed"; }
grep -q "ADR047_KULISCH_F64_KERNEL_SIO_PASS" "${TMP}/kf64_run.log" \
  || gate_fail "missing ADR047_KULISCH_F64_KERNEL_SIO_PASS"

kf64_cpp="${TMP}/krnl_kulisch_f64_sum.cpp"
./bin/souc compile examples/fpga/adr047_kulisch_f64_u250.sio -t fpga-u250 -o "${kf64_cpp}" > "${TMP}/kf64_hls.log" 2>&1 \
  || { cat "${TMP}/kf64_hls.log" >&2; gate_fail "souc compile -t fpga-u250 failed on adr047_kulisch_f64_u250.sio"; }
grep -q "SIO_FPGA_EMIT_OK" "${TMP}/kf64_hls.log" || gate_fail "missing SIO_FPGA_EMIT_OK for krnl_kulisch_f64_sum"
grep -q "HLS PIPELINE II=1" "${kf64_cpp}" || gate_fail "krnl_kulisch_f64_sum HLS missing PIPELINE II=1"
grep -q "HLS ARRAY_PARTITION" "${kf64_cpp}" || gate_fail "krnl_kulisch_f64_sum HLS missing ARRAY_PARTITION"
grep -q 'extern "C" void krnl_kulisch_f64_sum' "${kf64_cpp}" || gate_fail "HLS missing krnl_kulisch_f64_sum entrypoint"

# Positive 3: Dual CPU + HLS emission on Anti-Collapse TMR Datapath FPGA kernel
tmr_elf="${TMP}/adr047_tmr_datapath_u250.elf"
./bin/souc compile examples/fpga/adr047_tmr_datapath_u250.sio -o "${tmr_elf}" > "${TMP}/tmr_elf.log" 2>&1 \
  || { cat "${TMP}/tmr_elf.log" >&2; gate_fail "failed native compile of adr047_tmr_datapath_u250.sio"; }
chmod +x "${tmr_elf}"
"${tmr_elf}" > "${TMP}/tmr_run.log" 2>&1 \
  || { cat "${TMP}/tmr_run.log" >&2; gate_fail "adr047_tmr_datapath_u250 native run failed"; }
grep -q "ADR047_TMR_KERNEL_SIO_PASS" "${TMP}/tmr_run.log" \
  || gate_fail "missing ADR047_TMR_KERNEL_SIO_PASS"

tmr_cpp="${TMP}/krnl_tmr_datapath_u250.cpp"
./bin/souc compile examples/fpga/adr047_tmr_datapath_u250.sio -t fpga-u250 -o "${tmr_cpp}" > "${TMP}/tmr_hls.log" 2>&1 \
  || { cat "${TMP}/tmr_hls.log" >&2; gate_fail "souc compile -t fpga-u250 failed on adr047_tmr_datapath_u250.sio"; }
grep -q "SIO_FPGA_EMIT_OK" "${TMP}/tmr_hls.log" || gate_fail "missing SIO_FPGA_EMIT_OK for krnl_tmr_datapath_u250"
grep -q "HLS PIPELINE II=1" "${tmr_cpp}" || gate_fail "krnl_tmr_datapath_u250 HLS missing PIPELINE II=1"
grep -q "HLS INLINE off" "${tmr_cpp}" || gate_fail "krnl_tmr_datapath_u250 HLS missing INLINE off barrier"
grep -q "HLS FUNCTION_INSTANTIATE" "${tmr_cpp}" || gate_fail "krnl_tmr_datapath_u250 HLS missing FUNCTION_INSTANTIATE barrier"
grep -q 'extern "C" void krnl_tmr_datapath_u250' "${tmr_cpp}" || gate_fail "HLS missing krnl_tmr_datapath_u250 entrypoint"

# Positive 4: Host C++ simulation of both emitted HLS C++ files
CXX_BIN="${CXX:-}"
if [[ -z "${CXX_BIN}" ]]; then
  if command -v g++ >/dev/null 2>&1; then CXX_BIN="g++";
  elif command -v clang++ >/dev/null 2>&1; then CXX_BIN="clang++";
  fi
fi
[[ -n "${CXX_BIN}" ]] || gate_fail "no C++ compiler (g++/clang++) found for HLS host simulation"

cat > "${TMP}/tb_adr047.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>

extern "C" void krnl_kulisch_f64_sum(int64_t *xs, int64_t n, int64_t *out);
extern "C" void krnl_tmr_datapath_u250(int64_t *xs, int64_t *fault_a, int64_t *fault_b, int64_t n, int64_t *out);

int main() {
    static int64_t xs[4096] = {};
    int64_t out1[1] = {0};

    // Binary64 cancellation: +2^1000 + 1.0 + 2^-53 + 2^-53 - 2^1000 == 1.0 + 2^-52
    xs[0] = static_cast<int64_t>(0x7E70000000000000ULL);
    xs[1] = static_cast<int64_t>(0x3FF0000000000000ULL);
    xs[2] = static_cast<int64_t>(0x3CA0000000000000ULL);
    xs[3] = static_cast<int64_t>(0x3CA0000000000000ULL);
    xs[4] = static_cast<int64_t>(0xFE70000000000000ULL);
    krnl_kulisch_f64_sum(xs, 5, out1);
    if (out1[0] != static_cast<int64_t>(0x3FF0000000000001ULL)) {
        std::printf("HLS_KF64_FAIL c1=%llx\n", (unsigned long long)out1[0]);
        return 1;
    }

    // Subnormal extreme cancellation: +2^1023 + 2^-1074 - 2^1023 == 2^-1074
    xs[0] = static_cast<int64_t>(0x7FE0000000000000ULL);
    xs[1] = 1LL;
    xs[2] = static_cast<int64_t>(0xFFE0000000000000ULL);
    krnl_kulisch_f64_sum(xs, 3, out1);
    if (out1[0] != 1LL) {
        std::printf("HLS_KF64_FAIL c2=%llx\n", (unsigned long long)out1[0]);
        return 1;
    }

    // -0.0 + -0.0 == -0.0; +Inf + -Inf == qNaN
    xs[0] = static_cast<int64_t>(0x8000000000000000ULL);
    xs[1] = static_cast<int64_t>(0x8000000000000000ULL);
    krnl_kulisch_f64_sum(xs, 2, out1);
    if (static_cast<uint64_t>(out1[0]) != 0x8000000000000000ULL) {
        std::printf("HLS_KF64_FAIL c3=%llx\n", (unsigned long long)out1[0]);
        return 1;
    }

    xs[0] = static_cast<int64_t>(0x7FF0000000000000ULL);
    xs[1] = static_cast<int64_t>(0xFFF0000000000000ULL);
    krnl_kulisch_f64_sum(xs, 2, out1);
    if (static_cast<uint64_t>(out1[0]) != 0x7FF8000000000000ULL) {
        std::printf("HLS_KF64_FAIL c4=%llx\n", (unsigned long long)out1[0]);
        return 1;
    }

    // TMR datapath fault injection
    static int64_t txs[1024] = {};
    static int64_t fa[1024] = {};
    static int64_t fb[1024] = {};
    static int64_t tout[1024] = {};
    for (int i = 0; i < 64; ++i) {
        txs[i] = i * 3 - 25;
        fa[i] = (i % 2 == 0) ? 0xFFFFLL : 0xFFFFFFFFFFLL;
        fb[i] = (i % 2 == 0) ? (0xFFFFULL << 32) : 0LL;
    }
    krnl_tmr_datapath_u250(txs, fa, fb, 64, tout);
    for (int i = 0; i < 64; ++i) {
        int64_t gold = txs[i] * 7 + 19;
        if (tout[i] != gold) {
            std::printf("HLS_TMR_FAIL idx=%d\n", i);
            return 1;
        }
    }

    std::printf("HLS_ADR047_SIM_OK cases=5\n");
    return 0;
}
EOF
"${CXX_BIN}" -std=c++17 -O2 -o "${TMP}/tb_adr047" "${TMP}/tb_adr047.cpp" "${kf64_cpp}" "${tmr_cpp}" \
  || gate_fail "host ${CXX_BIN} failed to compile emitted ADR-047 HLS C++"
"${TMP}/tb_adr047" > "${TMP}/tb_adr047.log" 2>&1 \
  || { cat "${TMP}/tb_adr047.log" >&2; gate_fail "ADR-047 HLS C++ host simulation mismatch"; }
grep -q "HLS_ADR047_SIM_OK" "${TMP}/tb_adr047.log" || gate_fail "missing HLS_ADR047_SIM_OK"

gate_pass "adr047_triad_integrity_gate"
