#!/usr/bin/env bash
# ADR-048 Gate: Zero-Axiom IEEE-754 Epistemics, 144-Limb KulischF64DotAcc (`@exact_dot`),
# and Audited-Syndrome Datapath TMR (`E409..E414`)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
. "${SCRIPT_DIR}/../lib/classify_compile.sh"
gate_name "adr048_zero_axiom_dot_syndrome_gate"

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
  "tests/compile-fail/adr048_e409_finite_epistemic_unguarded_mul_zero.sio|E409"
  "tests/compile-fail/adr048_e410_finite_epistemic_unguarded_self_sub.sio|E410"
  "tests/compile-fail/adr048_e411_exact_dot_rounded_mul_add.sio|E411"
  "tests/compile-fail/adr048_e412_exact_dot_in_loop_round.sio|E412"
  "tests/compile-fail/adr048_e413_audited_tmr_missing_syndrome.sio|E413"
  "tests/compile-fail/adr048_e414_audited_tmr_discarded_or_double_correct.sio|E414"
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
  [[ -s "${neg_elf}" ]] && gate_fail "failed ADR-048 contract left ELF binary behind: ${neg_elf}"

  if [[ "${code}" == "E411" || "${code}" == "E412" || "${code}" == "E413" || "${code}" == "E414" ]]; then
    hls_neg="${TMP}/${base}.cpp"
    log_fpga="${TMP}/${base}.fpga.log"
    sounio_capture_rc RC_FPGA "${log_fpga}" -- ./bin/souc compile "${src}" -t fpga-u250 -o "${hls_neg}"
    sounio_expect_failed_exit "${RC_FPGA}" "${log_fpga}" \
      || gate_fail "expected failed exit from souc compile -t fpga-u250 on ${src} (rc=${RC_FPGA})"
    [[ -s "${hls_neg}" ]] && gate_fail "failed ADR-048 contract left HLS output behind: ${hls_neg}"
  fi

  neg_count=$((neg_count + 1))
done
echo "ADR048_NEG_PASS count=${neg_count}"

# Positive 1: End-to-end Triad witness (finite-guarded epistemics + 144-limb Kulisch dot + Audited TMR)
triad_elf="${TMP}/adr048_zero_axiom_dot_syndrome.elf"
./bin/souc compile tests/run-pass/adr048_zero_axiom_dot_syndrome.sio -o "${triad_elf}" > "${TMP}/triad_compile.log" 2>&1 \
  || { cat "${TMP}/triad_compile.log" >&2; gate_fail "failed to compile adr048_zero_axiom_dot_syndrome.sio"; }
chmod +x "${triad_elf}"
"${triad_elf}" > "${TMP}/triad_run.log" 2>&1 \
  || { cat "${TMP}/triad_run.log" >&2; gate_fail "adr048_zero_axiom_dot_syndrome.elf failed"; }
grep -q "ADR048_ZERO_AXIOM_DOT_SYNDROME_PASS" "${TMP}/triad_run.log" \
  || { cat "${TMP}/triad_run.log" >&2; gate_fail "missing ADR048_ZERO_AXIOM_DOT_SYNDROME_PASS"; }

# Positive 2: Dual CPU + HLS emission on 144-limb KulischF64DotAcc FPGA kernel
kdot_elf="${TMP}/adr048_kulisch_f64_dot_u250.elf"
./bin/souc compile examples/fpga/adr048_kulisch_f64_dot_u250.sio -o "${kdot_elf}" > "${TMP}/kdot_elf.log" 2>&1 \
  || { cat "${TMP}/kdot_elf.log" >&2; gate_fail "failed native compile of adr048_kulisch_f64_dot_u250.sio"; }
chmod +x "${kdot_elf}"
"${kdot_elf}" > "${TMP}/kdot_run.log" 2>&1 \
  || { cat "${TMP}/kdot_run.log" >&2; gate_fail "adr048_kulisch_f64_dot_u250 native run failed"; }
grep -q "ADR048_KULISCH_DOT_U250_SELFTEST_PASS" "${TMP}/kdot_run.log" \
  || gate_fail "missing ADR048_KULISCH_DOT_U250_SELFTEST_PASS"

kdot_cpp="${TMP}/krnl_kulisch_f64_dot_u250.cpp"
./bin/souc compile examples/fpga/adr048_kulisch_f64_dot_u250.sio -t fpga-u250 -o "${kdot_cpp}" > "${TMP}/kdot_hls.log" 2>&1 \
  || { cat "${TMP}/kdot_hls.log" >&2; gate_fail "souc compile -t fpga-u250 failed on adr048_kulisch_f64_dot_u250.sio"; }
grep -q "SIO_FPGA_EMIT_OK" "${TMP}/kdot_hls.log" || gate_fail "missing SIO_FPGA_EMIT_OK for krnl_kulisch_f64_dot_u250"
grep -q "HLS PIPELINE II=1" "${kdot_cpp}" || gate_fail "krnl_kulisch_f64_dot_u250 HLS missing PIPELINE II=1"
grep -q "HLS ARRAY_PARTITION" "${kdot_cpp}" || gate_fail "krnl_kulisch_f64_dot_u250 HLS missing ARRAY_PARTITION"
grep -q 'extern "C" void krnl_kulisch_f64_dot_u250' "${kdot_cpp}" || gate_fail "HLS missing krnl_kulisch_f64_dot_u250 entrypoint"

# Positive 3: Dual CPU + HLS emission on Audited Syndrome TMR Datapath FPGA kernel
tmr_elf="${TMP}/adr048_audited_syndrome_tmr_u250.elf"
./bin/souc compile examples/fpga/adr048_audited_syndrome_tmr_u250.sio -o "${tmr_elf}" > "${TMP}/tmr_elf.log" 2>&1 \
  || { cat "${TMP}/tmr_elf.log" >&2; gate_fail "failed native compile of adr048_audited_syndrome_tmr_u250.sio"; }
chmod +x "${tmr_elf}"
"${tmr_elf}" > "${TMP}/tmr_run.log" 2>&1 \
  || { cat "${TMP}/tmr_run.log" >&2; gate_fail "adr048_audited_syndrome_tmr_u250 native run failed"; }
grep -q "ADR048_AUDITED_TMR_U250_SELFTEST_PASS" "${TMP}/tmr_run.log" \
  || gate_fail "missing ADR048_AUDITED_TMR_U250_SELFTEST_PASS"

tmr_cpp="${TMP}/krnl_audited_syndrome_tmr_u250.cpp"
./bin/souc compile examples/fpga/adr048_audited_syndrome_tmr_u250.sio -t fpga-u250 -o "${tmr_cpp}" > "${TMP}/tmr_hls.log" 2>&1 \
  || { cat "${TMP}/tmr_hls.log" >&2; gate_fail "souc compile -t fpga-u250 failed on adr048_audited_syndrome_tmr_u250.sio"; }
grep -q "SIO_FPGA_EMIT_OK" "${TMP}/tmr_hls.log" || gate_fail "missing SIO_FPGA_EMIT_OK for krnl_audited_syndrome_tmr_u250"
grep -q "HLS PIPELINE II=1" "${tmr_cpp}" || gate_fail "krnl_audited_syndrome_tmr_u250 HLS missing PIPELINE II=1"
grep -q "HLS INLINE off" "${tmr_cpp}" || gate_fail "krnl_audited_syndrome_tmr_u250 HLS missing INLINE off barrier"
grep -q "HLS FUNCTION_INSTANTIATE" "${tmr_cpp}" || gate_fail "krnl_audited_syndrome_tmr_u250 HLS missing FUNCTION_INSTANTIATE barrier"
grep -q "tmr_syndrome_i64" "${tmr_cpp}" || gate_fail "krnl_audited_syndrome_tmr_u250 HLS missing tmr_syndrome_i64"
grep -q "tmr_status_i64" "${tmr_cpp}" || gate_fail "krnl_audited_syndrome_tmr_u250 HLS missing tmr_status_i64"
grep -q 'extern "C" void krnl_audited_syndrome_tmr_u250' "${tmr_cpp}" || gate_fail "HLS missing krnl_audited_syndrome_tmr_u250 entrypoint"

# Positive 4: Host C++ simulation of both emitted HLS C++ files
CXX_BIN="${CXX:-}"
if [[ -z "${CXX_BIN}" ]]; then
  if command -v g++ >/dev/null 2>&1; then CXX_BIN="g++";
  elif command -v clang++ >/dev/null 2>&1; then CXX_BIN="clang++";
  fi
fi
[[ -n "${CXX_BIN}" ]] || gate_fail "no C++ compiler (g++/clang++) found for HLS host simulation"

cat > "${TMP}/tb_adr048.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>

extern "C" void krnl_kulisch_f64_dot_u250(int64_t *xs, int64_t *ys, int64_t *out, int64_t n);
extern "C" void krnl_audited_syndrome_tmr_u250(int64_t *xs, int64_t *fa, int64_t *fb, int64_t *fc,
                                               int64_t *out_val, int64_t *out_syn, int64_t *out_sts, int64_t n);

int main() {
    static int64_t xs[1024] = {};
    static int64_t ys[1024] = {};
    int64_t out1[1] = {0};

    // Case 1: 1e100 * 1e100 + 3.0 * 1.0 - 1e100 * 1e100 == 3.0
    xs[0] = static_cast<int64_t>(0x54784d89bf8b6ce7ULL); ys[0] = static_cast<int64_t>(0x54784d89bf8b6ce7ULL);
    xs[1] = static_cast<int64_t>(0x4008000000000000ULL); ys[1] = static_cast<int64_t>(0x3FF0000000000000ULL);
    xs[2] = static_cast<int64_t>(0xD4784d89bf8b6ce7ULL); ys[2] = static_cast<int64_t>(0x54784d89bf8b6ce7ULL);
    krnl_kulisch_f64_dot_u250(xs, ys, out1, 3);
    if (out1[0] != static_cast<int64_t>(0x4008000000000000ULL)) {
        std::printf("HLS_KDOT_FAIL c1=%llx\n", (unsigned long long)out1[0]);
        return 1;
    }

    // Case 2: Subnormal exact dot (2^-537 * 2^-537 == 2^-1074)
    xs[0] = static_cast<int64_t>(0x7E70000000000000ULL); ys[0] = static_cast<int64_t>(0x7E70000000000000ULL);
    xs[1] = (static_cast<int64_t>(1023 - 537) << 52);    ys[1] = (static_cast<int64_t>(1023 - 537) << 52);
    xs[2] = static_cast<int64_t>(0xFE70000000000000ULL); ys[2] = static_cast<int64_t>(0x7E70000000000000ULL);
    krnl_kulisch_f64_dot_u250(xs, ys, out1, 3);
    if (out1[0] != 1LL) {
        std::printf("HLS_KDOT_FAIL c2=%llx\n", (unsigned long long)out1[0]);
        return 1;
    }

    // Case 3: Inf * 0.0 -> qNaN
    xs[0] = static_cast<int64_t>(0x7FF0000000000000ULL); ys[0] = 0LL;
    xs[1] = static_cast<int64_t>(0x3FF0000000000000ULL); ys[1] = static_cast<int64_t>(0x3FF0000000000000ULL);
    krnl_kulisch_f64_dot_u250(xs, ys, out1, 2);
    if (static_cast<uint64_t>(out1[0]) != 0x7FF8000000000000ULL) {
        std::printf("HLS_KDOT_FAIL c3=%llx\n", (unsigned long long)out1[0]);
        return 1;
    }

    // Audited Syndrome TMR simulation
    static int64_t txs[1024] = {};
    static int64_t fa[1024] = {};
    static int64_t fb[1024] = {};
    static int64_t fc[1024] = {};
    static int64_t ov[1024] = {};
    static int64_t osyn[1024] = {};
    int64_t osts[3] = {0, 0, 0};
    for (int i = 0; i < 64; ++i) {
        txs[i] = i * 3 - 25;
        if (i % 4 == 1) fa[i] = 0xFFFFLL;
        else if (i % 4 == 2) fb[i] = 0xFFFF0000LL;
        else if (i % 4 == 3) { fa[i] = 0x3LL; fb[i] = 0x5LL; }
    }
    krnl_audited_syndrome_tmr_u250(txs, fa, fb, fc, ov, osyn, osts, 64);
    for (int i = 0; i < 64; ++i) {
        int64_t gold = txs[i] * 7 + 19;
        if (i % 4 == 0 && (ov[i] != gold || osyn[i] != 0LL)) return 2;
        if ((i % 4 == 1 || i % 4 == 2) && (ov[i] != gold || osyn[i] == 0LL)) return 3;
        if (i % 4 == 3 && osyn[i] == 0LL) return 4;
    }
    if (osts[0] != 16 || osts[1] != 32 || osts[2] != 16) return 5;

    std::printf("HLS_ADR048_SIM_OK cases=5\n");
    return 0;
}
EOF
"${CXX_BIN}" -std=c++17 -O2 -o "${TMP}/tb_adr048" "${TMP}/tb_adr048.cpp" "${kdot_cpp}" "${tmr_cpp}" \
  || gate_fail "host ${CXX_BIN} failed to compile emitted ADR-048 HLS C++"
"${TMP}/tb_adr048" > "${TMP}/tb_adr048.log" 2>&1 \
  || { cat "${TMP}/tb_adr048.log" >&2; gate_fail "ADR-048 HLS C++ host simulation mismatch"; }
grep -q "HLS_ADR048_SIM_OK" "${TMP}/tb_adr048.log" || gate_fail "missing HLS_ADR048_SIM_OK"

gate_pass "adr048_zero_axiom_dot_syndrome_gate"
