#!/usr/bin/env bash
# ADR-044 Gate: Verified Spatial Compilation of Reproducible Floating-Point Reductions
# (`@pipeline`, `@clock`, `@memory_ports`, `@reproducible`, `@exact_rounded`, `E391..E394`)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
. "${SCRIPT_DIR}/../lib/classify_compile.sh"
gate_name "adr044_spatial_reproducible_fpga_gate"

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
  "tests/compile-fail/adr044_e391_f32_recurrence_ii1_infeasible.sio|E391"
  "tests/compile-fail/adr044_e391_i64_mul_recurrence_ii1_infeasible.sio|E391"
  "tests/compile-fail/adr044_e392_bram_port_contention_ii1.sio|E392"
  "tests/compile-fail/adr044_e393_reproducible_naive_f32_refused.sio|E393"
  "tests/compile-fail/adr044_e393_reproducible_cyclic_interleave_refused.sio|E393"
  "tests/compile-fail/adr044_e394_exact_rounded_midloop_double_round.sio|E394"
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

  hls_neg="${TMP}/${base}.cpp"
  log_fpga="${TMP}/${base}.fpga.log"
  sounio_capture_rc RC_FPGA "${log_fpga}" -- ./bin/souc compile "${src}" -t fpga-u250 -o "${hls_neg}"
  sounio_expect_failed_exit "${RC_FPGA}" "${log_fpga}" \
    || gate_fail "expected failed exit from souc compile -t fpga-u250 on ${src} (rc=${RC_FPGA})"
  [[ -s "${hls_neg}" ]] && gate_fail "failed spatial contract left HLS output behind: ${hls_neg}"

  neg_count=$((neg_count + 1))
done
echo "ADR044_NEG_PASS count=${neg_count}"

# Positive 1: Native CPU witness
run_elf="${TMP}/adr044_spatial_kulisch.elf"
./bin/souc compile tests/run-pass/adr044_spatial_kulisch_reproducible.sio -o "${run_elf}" > "${TMP}/run_compile.log" 2>&1 \
  || { cat "${TMP}/run_compile.log" >&2; gate_fail "failed to compile adr044_spatial_kulisch_reproducible.sio"; }
chmod +x "${run_elf}"
"${run_elf}" > "${TMP}/run_exec.log" 2>&1 \
  || { cat "${TMP}/run_exec.log" >&2; gate_fail "adr044_spatial_kulisch_reproducible.elf failed"; }
grep -q "ADR044_SPATIAL_KULISCH_PASS" "${TMP}/run_exec.log" \
  || { cat "${TMP}/run_exec.log" >&2; gate_fail "missing ADR044_SPATIAL_KULISCH_PASS"; }

# Positive 2: Dual CPU + HLS emission (-t fpga-u250) on examples/fpga/adr044_reproducible_kulisch_u250.sio
fpga_elf="${TMP}/adr044_fpga_kernel.elf"
./bin/souc compile examples/fpga/adr044_reproducible_kulisch_u250.sio -o "${fpga_elf}" > "${TMP}/fpga_elf.log" 2>&1 \
  || { cat "${TMP}/fpga_elf.log" >&2; gate_fail "failed native compile of adr044_reproducible_kulisch_u250.sio"; }
chmod +x "${fpga_elf}"
"${fpga_elf}" > "${TMP}/fpga_elf_run.log" 2>&1 \
  || { cat "${TMP}/fpga_elf_run.log" >&2; gate_fail "adr044_reproducible_kulisch_u250 native run failed"; }
grep -q "ADR044_FPGA_KERNEL_SIO_PASS" "${TMP}/fpga_elf_run.log" \
  || gate_fail "missing ADR044_FPGA_KERNEL_SIO_PASS"

hls_cpp="${TMP}/krnl_kulisch_sum.cpp"
./bin/souc compile examples/fpga/adr044_reproducible_kulisch_u250.sio -t fpga-u250 -o "${hls_cpp}" > "${TMP}/fpga_hls.log" 2>&1 \
  || { cat "${TMP}/fpga_hls.log" >&2; gate_fail "souc compile -t fpga-u250 failed on adr044_reproducible_kulisch_u250.sio"; }
grep -q "SIO_FPGA_EMIT_OK" "${TMP}/fpga_hls.log" || gate_fail "missing SIO_FPGA_EMIT_OK"
grep -q "HLS PIPELINE II=1" "${hls_cpp}" || gate_fail "emitted HLS missing PIPELINE II=1"
grep -q "HLS ARRAY_PARTITION" "${hls_cpp}" || gate_fail "emitted HLS missing ARRAY_PARTITION"
grep -q 'extern "C" void krnl_kulisch_sum' "${hls_cpp}" || gate_fail "emitted HLS missing krnl_kulisch_sum entrypoint"

CXX_BIN="${CXX:-}"
if [[ -z "${CXX_BIN}" ]]; then
  if command -v g++ >/dev/null 2>&1; then CXX_BIN="g++";
  elif command -v clang++ >/dev/null 2>&1; then CXX_BIN="clang++";
  fi
fi
[[ -n "${CXX_BIN}" ]] || gate_fail "no C++ compiler (g++/clang++) found for HLS host simulation"

cat > "${TMP}/tb_kulisch.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>

extern "C" void krnl_kulisch_sum(int64_t *xs, int64_t n, int64_t *out);

int main() {
    static int64_t xs[4096] = {};
    int64_t out[1] = {0};

    // Case 1: +2^126 + 1.0 + 2^-149 - 2^126 - 1.0 == +2^-149 (1)
    xs[0] = 2122317824LL;
    xs[1] = 1065353216LL;
    xs[2] = 1LL;
    xs[3] = 4269801472LL;
    xs[4] = 3212836864LL;
    krnl_kulisch_sum(xs, 5, out);
    if (out[0] != 1LL) { std::printf("HLS_FAIL c1=%lld\n", (long long)out[0]); return 1; }

    // Case 2: 1.0 + 2^-24 + 2^-24 == 1.0 + 2^-23 (0x3f800001 = 1065353217)
    xs[0] = 1065353216LL;
    xs[1] = 864026624LL;
    xs[2] = 864026624LL;
    krnl_kulisch_sum(xs, 3, out);
    if (out[0] != 1065353217LL) { std::printf("HLS_FAIL c2=%lld\n", (long long)out[0]); return 1; }

    // Case 3: Negative tie + cancellation to -2^-149 (0x80000001 = 2147483649)
    xs[0] = 4269801472LL;
    xs[1] = 3212836864LL;
    xs[2] = 2147483649LL;
    xs[3] = 2122317824LL;
    xs[4] = 1065353216LL;
    krnl_kulisch_sum(xs, 5, out);
    if (out[0] != 2147483649LL) { std::printf("HLS_FAIL c3=%lld\n", (long long)out[0]); return 1; }

    // Case 4: -0.0 + -0.0 == 0x80000000 (2147483648), +Inf + -Inf == qNaN (2143289344)
    xs[0] = 2147483648LL;
    xs[1] = 2147483648LL;
    krnl_kulisch_sum(xs, 2, out);
    if (out[0] != 2147483648LL) { std::printf("HLS_FAIL c4=%lld\n", (long long)out[0]); return 1; }

    xs[0] = 2139095040LL;
    xs[1] = 4286578688LL;
    xs[2] = 1065353216LL;
    krnl_kulisch_sum(xs, 3, out);
    if (out[0] != 2143289344LL) { std::printf("HLS_FAIL c5=%lld\n", (long long)out[0]); return 1; }

    std::printf("ADR044_HLS_SIM_PASS out=1065353217\n");
    return 0;
}
EOF

"${CXX_BIN}" -O2 -std=c++17 "${hls_cpp}" "${TMP}/tb_kulisch.cpp" -o "${TMP}/tb_kulisch.bin" > "${TMP}/cxx.log" 2>&1 \
  || { cat "${hls_cpp}" "${TMP}/cxx.log" >&2; gate_fail "HLS C++ host compile failed"; }
"${TMP}/tb_kulisch.bin" > "${TMP}/tb_run.log" 2>&1 \
  || { cat "${TMP}/tb_run.log" >&2; gate_fail "HLS host simulation failed"; }
grep -q "ADR044_HLS_SIM_PASS" "${TMP}/tb_run.log" \
  || { cat "${TMP}/tb_run.log" >&2; gate_fail "missing ADR044_HLS_SIM_PASS"; }

# ADR-037 x ADR-044: spatial preflight must preserve dual emission.
cat >"${TMP}/dual.sio" <<'SIO'
@pipeline(ii = 1)
@clock(mhz = 250)
@reproducible
@exact_rounded
reversible fn translate(s: &![i64; 2], delta: &[i64; 2]) with Mut {
    s[0] += delta[0]
    s[1] += delta[1]
}
fn main() -> i64 {
    0
}
SIO
./bin/souc compile "${TMP}/dual.sio" -t fpga-u250 -o "${TMP}/dual.cpp" >"${TMP}/dual.log" 2>&1 \
  || { cat "${TMP}/dual.log" >&2; gate_fail "dual spatial emission failed"; }
cat >"${TMP}/dual_tb.cpp" <<'CPP'
#include "dual.cpp"
int main() {
    int64_t s[2] = {9, -12}, delta[2] = {-5, 4};
    translate__rev_inv(s, delta);
    if (s[0] != 14 || s[1] != -16) return 1;
    translate(s, delta);
    return s[0] != 9 || s[1] != -12 || delta[0] != -5 || delta[1] != 4;
}
CPP
"${CXX_BIN}" -std=c++17 "${TMP}/dual_tb.cpp" -o "${TMP}/dual_tb" || gate_fail "missing dual entrypoints"
"${TMP}/dual_tb" || gate_fail "incorrect spatial inversion"
sed 's/ii = 1/ii = 2/' "${TMP}/dual.sio" >"${TMP}/dual_ii2.sio"
sounio_capture_rc RC_DUAL "${TMP}/dual_ii2.log" -- ./bin/souc compile "${TMP}/dual_ii2.sio" -t fpga-u250 -o "${TMP}/dual_ii2.cpp"
sounio_expect_failed_exit "${RC_DUAL}" "${TMP}/dual_ii2.log" || gate_fail "dual II=2 silently lowered as II=1"
[[ ! -e "${TMP}/dual_ii2.cpp" ]] || gate_fail "unexpected HLS after refusal"
echo "ADR044_DUAL_SPATIAL_PASS"

echo "ADR044_SPATIAL_REPRODUCIBLE_FPGA_GATE_PASS neg=${neg_count} pos=2 hls_sim=1"
gate_pass
