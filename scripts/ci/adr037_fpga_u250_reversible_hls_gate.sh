#!/usr/bin/env bash
# adr037_fpga_u250_reversible_hls_gate.sh — ADR-037 §16.2 Single-Source Dual Reversible
# Vitis HLS (`souc -t fpga-u250`) & host C++ simulation (no synthesis or device claim).
#
# Verifies:
#   1. Single-source `reversible fn` / `kernel reversible fn` files compile through
#      `souc compile -t fpga-u250` to dual Vitis HLS C++ entrypoints (`f` + `f__rev_inv`)
#      with `#pragma STDC FP_CONTRACT OFF`, `#pragma HLS PIPELINE II=1`,
#      `#pragma HLS ARRAY_PARTITION variable=... complete dim=1`, deterministic `qlift_rn`,
#      and zero `std::fma`.
#   2. Fail-closed refusal (`SIO_FPGA_EMIT_FAIL`) for out-of-subset / non-reversible
#      constructs (`while`, Landauer plain assignment `=`, `std::fma`) via shared classifier.
#   3. Emitted Vitis HLS C++ compiles cleanly under `-std=c++23 -O2 -Wall -Wextra -Werror -ffp-contract=off`.
#   4. Host C++23 simulation of emitted HLS forward + `__rev_inv` matches native Sounio
#      `x86_64` bit-for-bit across:
#        - 100,000 randomized 16D roundtrips (`16/16` words) + digest parity
#        - Sol's 6-step replay (`96/96` words) + Day-4 `[21,23] -> [20,23]` `2/24 -> 1/24` localization
#        - 4,096-patient x 30-day 32D Pathion x circ28 x PLGA x CYP3A4 cohort counterfactual
#          (`32/32` words restored, `0` Liouville err, `0` dark-fiber leak, `cohort_hash=2138716f0d0568a7`)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
. "${SCRIPT_DIR}/../lib/classify_compile.sh"
gate_name "adr037_fpga_u250_reversible_hls_gate"

REQUIRE_PASS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --require-pass) REQUIRE_PASS=1; shift ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-${REPO_ROOT}/stdlib}"
MADAROS_STACK_KB="${MADAROS_STACK_KB:-524288}"
if [[ "${MADAROS_STACK_KB}" == "0" ]]; then
  ulimit -s unlimited 2>/dev/null || true
else
  ulimit -s "${MADAROS_STACK_KB}" 2>/dev/null || true
fi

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

# Resolve C++23 compiler (g++ or zig c++ in Slurm container).
CXX_CMD=()
if [[ -n "${CXX:-}" ]]; then
  read -r -a CXX_CMD <<< "${CXX}"
elif command -v g++ >/dev/null 2>&1; then
  CXX_CMD=(g++)
elif [[ -x "/orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig" ]]; then
  CXX_CMD=("/orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig" "c++")
else
  if [[ "${REQUIRE_PASS}" -eq 1 ]]; then
    gate_fail "no C++23 compiler (g++ or zig c++) available"
  fi
  gate_skip "no C++23 compiler available"
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/adr037-fpga-hls-gate.XXXXXX")"
trap 'rm -rf "${TMP}"' EXIT

SRC_16D="examples/fpga/adr037_reversible_clinical_u250.sio"
SRC_32D="examples/fpga/adr037_r5_pathion32_u250.sio"
require_file "${SRC_16D}" "missing 16D FPGA witness: ${SRC_16D}"
require_file "${SRC_32D}" "missing 32D FPGA witness: ${SRC_32D}"

# 1. Verify single-source invariant on both FPGA witnesses.
for f in "${SRC_16D}" "${SRC_32D}"; do
  kcnt="$(grep -cE '^[[:space:]]*(pub[[:space:]]+)?(kernel[[:space:]]+)?reversible[[:space:]]+(kernel[[:space:]]+)?fn[[:space:]]+' "$f" || true)"
  if [[ "$kcnt" -ne 1 ]]; then
    gate_fail "$f must declare exactly 1 reversible fn (got $kcnt)"
  fi
  if grep -qE 'fn[[:space:]]+.*__rev_inv' "$f"; then
    gate_fail "$f must not hand-write __rev_inv"
  fi
  require_text "qlift_rn(" "$f"
done

# 2. Emit Vitis HLS C++ for both witnesses via souc -t fpga-u250.
CPP_16D="${TMP}/clinical_16d_u250.cpp"
CPP_32D="${TMP}/pathion_32d_u250.cpp"

./bin/souc compile "${SRC_16D}" -t fpga-u250 -o "${CPP_16D}" >"${TMP}/emit_16d.log" 2>&1 \
  || { cat "${TMP}/emit_16d.log" >&2 || true; gate_fail "souc -t fpga-u250 failed on ${SRC_16D}"; }
require_text "SIO_FPGA_EMIT_OK" "${TMP}/emit_16d.log"
require_nonempty_file "${CPP_16D}"

./bin/souc compile "${SRC_32D}" -t fpga-u250 -o "${CPP_32D}" >"${TMP}/emit_32d.log" 2>&1 \
  || { cat "${TMP}/emit_32d.log" >&2 || true; gate_fail "souc -t fpga-u250 failed on ${SRC_32D}"; }
require_text "SIO_FPGA_EMIT_OK" "${TMP}/emit_32d.log"
require_nonempty_file "${CPP_32D}"

# 3. Audit dual entrypoints, HLS pragmas, inverse loop/ensure synthesis, and zero std::fma.
require_text 'extern "C" void clinical_pk_fpga_step(' "${CPP_16D}"
require_text 'extern "C" void clinical_pk_fpga_step__rev_inv(' "${CPP_16D}"
require_text "#pragma STDC FP_CONTRACT OFF" "${CPP_16D}"
require_text "#pragma HLS ARRAY_PARTITION variable=s complete dim=1" "${CPP_16D}"
require_text "#pragma HLS INTERFACE m_axi port=s offset=slave bundle=gmem" "${CPP_16D}"
require_text "for (int64_t k = (4) - 1; k >= (1); k--)" "${CPP_16D}"
require_min_count "$(count_matches "s[14] > 400" "${CPP_16D}" --fixed)" 2 "preserved forward and inverse guard"
require_min_count "$(count_matches "#pragma HLS PIPELINE II=1" "${CPP_16D}" --fixed)" 2 "PIPELINE II=1 in ${CPP_16D}"
require_min_count "$(count_matches "#pragma HLS ARRAY_PARTITION" "${CPP_16D}" --fixed)" 2 "ARRAY_PARTITION in ${CPP_16D}"
if [[ "$(count_matches "std::fma" "${CPP_16D}" --fixed)" -ne 0 ]]; then
  gate_fail "forbidden std::fma found in ${CPP_16D}"
fi

require_text 'extern "C" void clinical_32d_circ28_step(' "${CPP_32D}"
require_text 'extern "C" void clinical_32d_circ28_step__rev_inv(' "${CPP_32D}"
require_text "#pragma STDC FP_CONTRACT OFF" "${CPP_32D}"
require_text "#pragma HLS ARRAY_PARTITION variable=s complete dim=1" "${CPP_32D}"
require_min_count "$(count_matches "#pragma HLS PIPELINE II=1" "${CPP_32D}" --fixed)" 2 "PIPELINE II=1 in ${CPP_32D}"
require_min_count "$(count_matches "#pragma HLS ARRAY_PARTITION" "${CPP_32D}" --fixed)" 2 "ARRAY_PARTITION in ${CPP_32D}"
if [[ "$(count_matches "std::fma" "${CPP_32D}" --fixed)" -ne 0 ]]; then
  gate_fail "forbidden std::fma found in ${CPP_32D}"
fi
echo "PASS [hls-emit] dual entrypoints + II=1 + ARRAY_PARTITION + FP_CONTRACT OFF + fma=0 verified"

# 3b. Verify `kernel reversible fn` + `swap(&!(*a), &!(*b))` emission and C++23 roundtrip.
cat > "${TMP}/swap_kernel.sio" <<'EOF'
kernel reversible fn swap_f64_pair(a: &!f64, b: &!f64) with Mut {
    swap(&!(*a), &!(*b))
}
fn main() -> i32 { 0 }
EOF
./bin/souc compile "${TMP}/swap_kernel.sio" -t fpga-u250 -o "${TMP}/swap_kernel.cpp" >"${TMP}/emit_swap.log" 2>&1 \
  || { cat "${TMP}/emit_swap.log" >&2 || true; gate_fail "souc -t fpga-u250 failed on swap_kernel.sio"; }
require_text 'extern "C" void swap_f64_pair(double& a, double& b)' "${TMP}/swap_kernel.cpp"
require_text 'extern "C" void swap_f64_pair__rev_inv(double& a, double& b)' "${TMP}/swap_kernel.cpp"
require_text "_sio_swap_tmp" "${TMP}/swap_kernel.cpp"
cat > "${TMP}/tb_swap.cpp" <<'EOF'
#include <cstdint>
#include <cstring>
extern "C" void swap_f64_pair(double& a, double& b);
extern "C" void swap_f64_pair__rev_inv(double& a, double& b);
int main() {
    double a = 1.125, b = -3.75;
    swap_f64_pair(a, b);
    if (a != -3.75 || b != 1.125) return 1;
    swap_f64_pair__rev_inv(a, b);
    if (a != 1.125 || b != -3.75) return 2;
    return 0;
}
EOF
"${CXX_CMD[@]}" -std=c++23 -O2 -Wall -Wextra -Werror -ffp-contract=off \
  -o "${TMP}/tb_swap" "${TMP}/swap_kernel.cpp" "${TMP}/tb_swap.cpp" \
  || gate_fail "C++23 -Werror build failed for swap_kernel.cpp"
"${TMP}/tb_swap" || gate_fail "swap_kernel C++23 roundtrip failed"
echo "PASS [hls-swap-kernel] kernel reversible fn + f64 swap verified"

# 4. Negative refusal controls (fail-closed, no artifact left behind).
cat > "${TMP}/neg_while.sio" <<'EOF'
reversible fn bad_while(s: &![i64; 16], n: i64) with Mut {
    var i: i64 = 0
    while i < n {
        s[0] += 1
        i += 1
    }
}
fn main() -> i32 { 0 }
EOF

cat > "${TMP}/neg_landauer.sio" <<'EOF'
reversible fn bad_erase(s: &![i64; 16]) with Mut {
    s[0] = 0
}
fn main() -> i32 { 0 }
EOF

cat > "${TMP}/neg_fma.sio" <<'EOF'
reversible fn bad_fma(s: &![i64; 16], x: f64) with Mut {
    let y = std::fma(x, 2.0, 1.0)
    s[0] += qlift_rn(y, 131072)
}
fn main() -> i32 { 0 }
EOF

sed 's/} ensure (s\[14\] > 400)/} ensure (s[2] > 0)/' "$SRC_16D" > "$TMP/neg_guard.sio"
require_text "} ensure (s[2] > 0)" "$TMP/neg_guard.sio"

neg_ok=0
for tag in neg_while neg_landauer neg_fma neg_guard; do
  sounio_capture_rc NEG_RC "${TMP}/${tag}.log" -- ./bin/souc compile "${TMP}/${tag}.sio" -t fpga-u250 -o "${TMP}/${tag}.cpp"
  sounio_expect_failed_exit "${NEG_RC}" "${TMP}/${tag}.log" \
    || gate_fail "${tag}.sio was unexpectedly accepted by fpga-u250 (rc=${NEG_RC}, $(sounio_refusal_reason))"
  [[ -s "${TMP}/${tag}.cpp" ]] && gate_fail "${tag}.sio left an HLS artifact behind"
  echo "PASS [${tag}] refused by fpga-u250 (rc=${NEG_RC}, no artifact)"
  neg_ok=$((neg_ok + 1))
done
require_min_count "${neg_ok}" 4 "negative refusal controls"

# 5. Native Sounio x86_64 execution of 16D and 32D witnesses.
NAT_16D_BIN="${TMP}/native_16d.elf"
NAT_32D_BIN="${TMP}/native_32d.elf"
# Instrument the native witness only. Keep the emitted HLS source untouched.
# Record the counterfactual inside the probe, before uncomputation.
sed '/digest_100k = fnv_mix(digest_100k, st\[0\])/i\
        var trace_i: i64 = 0\
        while trace_i < 16 { print_int(st[trace_i as usize]); println(""); trace_i = trace_i + 1 }
' "$SRC_16D" > "$TMP/native16.sio"
sed '
/let obs_heart = st\[2\]/i\
        var trace_i: i64 = 0\
        while trace_i < 32 { print_int(st[trace_i as usize]); println(""); trace_i = trace_i + 1 }
/^fn probe_heart_mass_q17/s/-> i64 {/-> i64 with IO, Mut, Panic {/
/^fn probe_heart_mass_q17/a\
    var trace_i: i64 = 0\
    while trace_i < 32 { print_int((*s)[trace_i as usize]); println(""); trace_i = trace_i + 1 }
' "$SRC_32D" > "$TMP/native32.sio"

compare_words() {
  local dim=$1 n=$2
  for side in nat hls; do
    head -n "$n" "$TMP/$side$dim.run.log" > "$TMP/$side$dim.words"
    [[ $(grep -Ec '^-?[0-9]+$' "$TMP/$side$dim.words") == "$n" ]] || gate_fail "missing $side $dim words"
  done
  cmp "$TMP/nat$dim.words" "$TMP/hls$dim.words" || gate_fail "$dim forward state mismatch"
  for bit in 62 63; do
    # Slot 11 was outside the old four-slot checksum.
    awk -v v="$(( $(sed -n '12p' "$TMP/hls$dim.words") ^ (1 << bit) ))" 'NR==12 {$0=v} {print}' \
      "$TMP/hls$dim.words" > "$TMP/mutated"
    if cmp -s "$TMP/nat$dim.words" "$TMP/mutated"; then gate_fail "missed bit $bit"; fi
  done
  echo "PASS [host ${dim}D] $n signed words equal, bit 62/63 controls rejected"
  sha256sum "$TMP/nat$dim.words" "$TMP/hls$dim.words"
}

./bin/souc compile "$TMP/native16.sio" -o "${NAT_16D_BIN}" >"${TMP}/nat16.compile.log" 2>&1 \
  || { cat "${TMP}/nat16.compile.log" >&2 || true; gate_fail "native compile failed for ${SRC_16D}"; }
require_elf "${NAT_16D_BIN}" "native 16D ELF missing"
chmod +x "${NAT_16D_BIN}"
"${NAT_16D_BIN}" >"${TMP}/nat16.run.log" 2>&1 \
  || { tail -n 2 "${TMP}/nat16.run.log" >&2 || true; gate_fail "native 16D run failed"; }
tail -n 2 "${TMP}/nat16.run.log"
require_text "100k_roundtrip=100000/100000" "${TMP}/nat16.run.log"
require_text "sol_replay=96/96" "${TMP}/nat16.run.log"
require_text "unscaled_hits=2/24 scaled_hits=1/24 unique_tid=8" "${TMP}/nat16.run.log"
require_text "ADR037_FPGA_U250_16D_PASS" "${TMP}/nat16.run.log"
NAT_16D_DIGEST="$(sed -n 's/.*digest_100k=\([0-9a-f]\{16\}\).*/\1/p' "${TMP}/nat16.run.log" | head -n 1)"
require_nonempty "${NAT_16D_DIGEST}" "native 16D digest_100k"

./bin/souc compile "$TMP/native32.sio" -o "${NAT_32D_BIN}" >"${TMP}/nat32.compile.log" 2>&1 \
  || { cat "${TMP}/nat32.compile.log" >&2 || true; gate_fail "native compile failed for ${SRC_32D}"; }
require_elf "${NAT_32D_BIN}" "native 32D ELF missing"
chmod +x "${NAT_32D_BIN}"
"${NAT_32D_BIN}" >"${TMP}/nat32.run.log" 2>&1 \
  || { tail -n 2 "${TMP}/nat32.run.log" >&2 || true; gate_fail "native 32D run failed"; }
tail -n 2 "${TMP}/nat32.run.log"
require_text "restored=4096/4096" "${TMP}/nat32.run.log"
require_text "max_liouville_err=0 global_max_base_leak=0" "${TMP}/nat32.run.log"
require_text "ADR037_R5_PATHION32_U250_PASS" "${TMP}/nat32.run.log"
NAT_32D_HASH="$(sed -n 's/.*cohort_hash=\([0-9a-f]\{16\}\).*/\1/p' "${TMP}/nat32.run.log" | head -n 1)"
require_nonempty "${NAT_32D_HASH}" "native 32D cohort_hash"
if [[ "${NAT_32D_HASH}" != "2138716f0d0568a7" ]]; then
  gate_fail "native 32D cohort_hash=${NAT_32D_HASH} != expected 2138716f0d0568a7"
fi

# 6. Host C++23 (-std=c++23 -O2 -Wall -Wextra -Werror -ffp-contract=off) Vitis HLS simulation.
cat > "${TMP}/tb_16d.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>
#include <cstring>

extern "C" void clinical_pk_fpga_step(
    int64_t s[16], int64_t m_day, int64_t m_low, int64_t m_high,
    int64_t dose_ug, int64_t day, int64_t q_scale);
extern "C" void clinical_pk_fpga_step__rev_inv(
    int64_t s[16], int64_t m_day, int64_t m_low, int64_t m_high,
    int64_t dose_ug, int64_t day, int64_t q_scale);

static inline int64_t prng_next(int64_t x) {
    uint64_t ux = static_cast<uint64_t>(x);
    ux ^= (ux << 13);
    x = static_cast<int64_t>(ux);
    x ^= (x >> 7);
    ux = static_cast<uint64_t>(x);
    ux ^= (ux << 17);
    return static_cast<int64_t>(ux);
}

static inline int64_t fnv_mix(int64_t h, int64_t word) {
    int64_t lo = h & 2147483647LL;
    int64_t hi = (h >> 31) & 2147483647LL;
    int64_t w0 = word & 2147483647LL;
    int64_t w1 = (word >> 31) & 2147483647LL;
    lo = static_cast<int64_t>(static_cast<uint64_t>(lo ^ w0) * 16777619ULL) & 2147483647LL;
    hi = static_cast<int64_t>(static_cast<uint64_t>(hi ^ w1) * 2654435761ULL) & 2147483647LL;
    return (hi << 31) | lo;
}

static void fill_sol_seed(int64_t st[16]) {
    st[0] = 42; st[1] = 19; st[2] = 77; st[3] = 131;
    st[4] = 37; st[5] = 11; st[6] = 0; st[7] = 61;
    st[8] = 1023; st[9] = 4091; st[10] = 8191; st[11] = 16381;
    st[12] = 32749; st[13] = 37; st[14] = 131071; st[15] = 0;
}

static void fill_sol_log(int64_t obs[18]) {
    obs[0] = 2; obs[1] = 12; obs[2] = 14;
    obs[3] = 3; obs[4] = 16; obs[5] = 19;
    obs[6] = 4; obs[7] = 21; obs[8] = 23;
    obs[9] = 5; obs[10] = 25; obs[11] = 28;
    obs[12] = 6; obs[13] = 29; obs[14] = 32;
    obs[15] = 7; obs[16] = 33; obs[17] = 36;
}

int main() {
    int64_t st[16] = {
        42000, 19000, 777, 131, 909, 251, 419, 613,
        1023, 4091, 8191, 16381, 32749, 65521, 131071, 262139
    };
    int64_t ref_st[16] = {};
    int64_t rng = static_cast<int64_t>(0x123456789abcdef1ULL);
    int64_t exact_100k = 0;
    int64_t digest_100k = 2166136261LL;

    for (int64_t idx = 0; idx < 100000; idx++) {
        std::memcpy(ref_st, st, sizeof(st));
        rng = prng_next(rng);
        int64_t dose_r = 100 + (rng & 2047LL);
        int64_t day_r = idx & 31LL;
        int64_t md = 2 + (idx % 6);
        int64_t ml = 12 + (idx & 15LL);
        int64_t mh = ml + 3;
        clinical_pk_fpga_step(st, md, ml, mh, dose_r, day_r, 131072);
        for (int j = 0; j < 16; ++j) std::printf("%lld\n", (long long)st[j]);
        digest_100k = fnv_mix(digest_100k, st[0]);
        digest_100k = fnv_mix(digest_100k, st[4]);
        digest_100k = fnv_mix(digest_100k, st[8]);
        digest_100k = fnv_mix(digest_100k, st[15]);
        clinical_pk_fpga_step__rev_inv(st, md, ml, mh, dose_r, day_r, 131072);
        if (std::memcmp(st, ref_st, sizeof(st)) == 0) {
            exact_100k++;
        }
        clinical_pk_fpga_step(st, md, ml, mh, dose_r, day_r, 131072);
    }

    int64_t sol[16] = {};
    int64_t sol_obs[18] = {};
    int64_t sol_hist[96] = {};
    fill_sol_seed(sol);
    fill_sol_log(sol_obs);
    for (int64_t d = 0; d < 6; d++) {
        for (int w = 0; w < 16; w++) sol_hist[d * 16 + w] = sol[w];
        clinical_pk_fpga_step(sol, sol_obs[d * 3], sol_obs[d * 3 + 1], sol_obs[d * 3 + 2], 600, d, 131072);
    }
    int64_t replay_words = 0;
    for (int64_t rd = 5; rd >= 0; rd--) {
        clinical_pk_fpga_step__rev_inv(sol, sol_obs[rd * 3], sol_obs[rd * 3 + 1], sol_obs[rd * 3 + 2], 600, rd, 131072);
        for (int w = 0; w < 16; w++) {
            if (sol[w] == sol_hist[rd * 16 + w]) replay_words++;
        }
    }

    int64_t seed16[16] = {}, fin_unscaled[16] = {}, fin_scaled[16] = {};
    fill_sol_seed(seed16);
    fill_sol_seed(fin_unscaled);
    fill_sol_seed(fin_scaled);
    for (int64_t d = 0; d < 6; d++) {
        clinical_pk_fpga_step(fin_unscaled, sol_obs[d * 3], sol_obs[d * 3 + 1], sol_obs[d * 3 + 2], 600, d, 1);
        clinical_pk_fpga_step(fin_scaled, sol_obs[d * 3], sol_obs[d * 3 + 1], sol_obs[d * 3 + 2], 600, d, 131072);
    }

    int64_t hits_unscaled = 0, hits_scaled = 0, unique_tid = -1;
    for (int64_t t = 0; t < 24; t++) {
        int64_t cand_u[16], cand_s[16], cobs[18];
        std::memcpy(cand_u, fin_unscaled, sizeof(cand_u));
        std::memcpy(cand_s, fin_scaled, sizeof(cand_s));
        fill_sol_log(cobs);
        int64_t target_day = t / 4;
        int64_t variant = t % 4;
        if (target_day == 2) {
            if (variant == 0) { cobs[7] = 21; cobs[8] = 23; }
            else if (variant == 1) { cobs[7] = 21; cobs[8] = 24; }
            else if (variant == 2) { cobs[7] = 20; cobs[8] = 23; }
            else { cobs[7] = 22; cobs[8] = 23; }
        } else {
            cobs[7] = 20;
            int64_t off = target_day * 3;
            if (variant == 0) cobs[off + 1]--;
            else if (variant == 1) cobs[off + 1]++;
            else if (variant == 2) cobs[off + 2]--;
            else cobs[off + 2]++;
        }
        for (int64_t rd = 5; rd >= 0; rd--) {
            clinical_pk_fpga_step__rev_inv(cand_u, cobs[rd * 3], cobs[rd * 3 + 1], cobs[rd * 3 + 2], 600, rd, 1);
            clinical_pk_fpga_step__rev_inv(cand_s, cobs[rd * 3], cobs[rd * 3 + 1], cobs[rd * 3 + 2], 600, rd, 131072);
        }
        if (std::memcmp(cand_u, seed16, sizeof(seed16)) == 0) hits_unscaled++;
        if (std::memcmp(cand_s, seed16, sizeof(seed16)) == 0) {
            hits_scaled++;
            unique_tid = t;
        }
    }

    std::printf("HLS_16D 100k_roundtrip=%lld/100000 digest_100k=%016llx sol_replay=%lld/96 unscaled_hits=%lld/24 scaled_hits=%lld/24 unique_tid=%lld\n",
                (long long)exact_100k, (unsigned long long)digest_100k,
                (long long)replay_words, (long long)hits_unscaled,
                (long long)hits_scaled, (long long)unique_tid);

    if (exact_100k != 100000 || replay_words != 96 || hits_unscaled != 2 || hits_scaled != 1 || unique_tid != 8) {
        return 1;
    }
    return 0;
}
EOF

cat > "${TMP}/tb_32d.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>
#include <cstring>

extern "C" void clinical_32d_circ28_step(int64_t s[32], int64_t u, int64_t day);
extern "C" void clinical_32d_circ28_step__rev_inv(int64_t s[32], int64_t u, int64_t day);

static inline int64_t wmul(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

static inline int64_t pack_regimen(int64_t poly_id, int64_t dose_ug, int64_t pheno_id, int64_t scale_q12) {
    return (poly_id & 3LL) | ((dose_ug & 4095LL) << 2) | ((pheno_id & 3LL) << 14) | ((scale_q12 & 65535LL) << 16);
}

static inline int64_t fnv1a_step(int64_t h, int64_t word) {
    int64_t lo = h & 2147483647LL;
    int64_t hi = (h >> 31) & 2147483647LL;
    int64_t w0 = word & 2147483647LL;
    int64_t w1 = (word >> 31) & 2147483647LL;
    lo = wmul(lo ^ w0, 16777619LL) & 2147483647LL;
    hi = wmul(hi ^ w1, 2654435761LL) & 2147483647LL;
    return (hi << 31) | lo;
}

static inline int64_t patient_scale_q12(int64_t pid) {
    int64_t z = wmul(pid + 1, 7046029254386353131LL);
    z = wmul(z ^ (z >> 30), -4658895280553007687LL);
    z = wmul(z ^ (z >> 27), -7723592293110705685LL);
    z = z ^ (z >> 31);
    int64_t u0 = z & 511LL;
    int64_t u1 = (z >> 9) & 511LL;
    int64_t u2 = (z >> 18) & 511LL;
    int64_t u3 = (z >> 27) & 511LL;
    return 3072 + u0 + u1 + u2 + u3;
}

static int64_t dark_annihilator_leak_32(const int64_t s[32]) {
    int64_t leak = 0;
    if (s[23] != -s[4]) leak++;
    if (s[22] != s[5]) leak++;
    if (s[21] != -s[6]) leak++;
    if (s[20] != s[7]) leak++;
    if (s[27] != -s[8]) leak++;
    if (s[26] != s[9]) leak++;
    if (s[25] != -s[10]) leak++;
    if (s[24] != s[11]) leak++;
    if (s[31] != -s[12]) leak++;
    if (s[30] != s[13]) leak++;
    if (s[29] != -s[14]) leak++;
    if (s[28] != s[15]) leak++;
    return leak;
}

int main() {
    const int64_t n_patients = 4096;
    const int64_t k_from = 7;
    int64_t h = 2166136261LL;
    int64_t restored = 0;
    int64_t max_l = 0;
    int64_t max_d = 0;

    for (int64_t pid = 0; pid < n_patients; pid++) {
        int64_t pheno_id = pid & 3LL;
        int64_t scale_q12 = patient_scale_q12(pid);
        int64_t u_obs = pack_regimen(0, 600, pheno_id, scale_q12);
        int64_t u_cf = pack_regimen(1, 300, pheno_id, scale_q12);

        int64_t st[32] = {};
        st[0] = 1000LL * 131072LL;
        int64_t init_mass = st[0];
        int64_t max_l_err = 0;
        int64_t max_d_leak = 0;

        for (int64_t d = 0; d < 30; d++) {
            clinical_32d_circ28_step(st, u_obs, d);
            int64_t tot = st[0] + st[1] + st[2] + st[3] + st[16] + st[17] + st[18] + st[19];
            int64_t le = (tot >= init_mass) ? (tot - init_mass) : (init_mass - tot);
            if (le > max_l_err) max_l_err = le;
            int64_t dl = dark_annihilator_leak_32(st);
            if (dl > max_d_leak) max_d_leak = dl;
        }

        for (int j = 0; j < 32; ++j) std::printf("%lld\n", (long long)st[j]);
        int64_t obs_heart = st[2];
        int64_t saved[32];
        std::memcpy(saved, st, sizeof(st));

        // Pearl Rung-3 O(1) Counterfactual: Abduction -> Action -> Probe -> Uncompute & Replay
        for (int64_t d = 29; d >= k_from; d--) {
            clinical_32d_circ28_step__rev_inv(st, u_obs, d);
        }
        for (int64_t d = k_from; d < 30; d++) {
            clinical_32d_circ28_step(st, u_cf, d);
        }
        for (int j = 0; j < 32; ++j) std::printf("%lld\n", (long long)st[j]);
        int64_t cf_heart = st[2];
        for (int64_t d = 29; d >= k_from; d--) {
            clinical_32d_circ28_step__rev_inv(st, u_cf, d);
        }
        for (int64_t d = k_from; d < 30; d++) {
            clinical_32d_circ28_step(st, u_obs, d);
        }

        int64_t diff_words = 0;
        int64_t sh = 2166136261LL;
        for (int i = 0; i < 32; i++) {
            if (st[i] != saved[i]) diff_words++;
            sh = fnv1a_step(sh, st[i]);
        }
        if (diff_words == 0) restored++;
        if (max_l_err > max_l) max_l = max_l_err;
        if (max_d_leak > max_d) max_d = max_d_leak;

        h = fnv1a_step(h, obs_heart);
        h = fnv1a_step(h, cf_heart);
        h = fnv1a_step(h, diff_words);
        h = fnv1a_step(h, max_l_err);
        h = fnv1a_step(h, max_d_leak);
        h = fnv1a_step(h, sh);
    }

    std::printf("HLS_HOST cohort_hash=%016llx restored=%lld/%lld max_liouville_err=%lld global_max_base_leak=%lld\n",
                (unsigned long long)h, (long long)restored, (long long)n_patients,
                (long long)max_l, (long long)max_d);

    if (restored != n_patients || max_l != 0 || max_d != 0) {
        return 1;
    }
    return 0;
}
EOF

"${CXX_CMD[@]}" -std=c++23 -O2 -Wall -Wextra -Werror -ffp-contract=off \
  -o "${TMP}/tb_16d" "${CPP_16D}" "${TMP}/tb_16d.cpp" -lm \
  || gate_fail "C++23 -Werror build failed for ${CPP_16D}"
"${TMP}/tb_16d" >"${TMP}/hls16.run.log" 2>&1 \
  || { tail -n 2 "${TMP}/hls16.run.log" >&2 || true; gate_fail "HLS 16D testbench failed"; }
tail -n 1 "${TMP}/hls16.run.log"
compare_words 16 1600000
HLS_16D_DIGEST="$(sed -n 's/.*digest_100k=\([0-9a-f]\{16\}\).*/\1/p' "${TMP}/hls16.run.log" | head -n 1)"
if [[ "${HLS_16D_DIGEST}" != "${NAT_16D_DIGEST}" ]]; then
  gate_fail "16D parity mismatch: HLS=${HLS_16D_DIGEST} != x86_64=${NAT_16D_DIGEST}"
fi
echo "PASS [16D-parity] HLS == native x86_64 digest_100k=${HLS_16D_DIGEST} (0 bit diffs)"

"${CXX_CMD[@]}" -std=c++23 -O2 -Wall -Wextra -Werror -ffp-contract=off \
  -o "${TMP}/tb_32d" "${CPP_32D}" "${TMP}/tb_32d.cpp" -lm \
  || gate_fail "C++23 -Werror build failed for ${CPP_32D}"
"${TMP}/tb_32d" >"${TMP}/hls32.run.log" 2>&1 \
  || { tail -n 2 "${TMP}/hls32.run.log" >&2 || true; gate_fail "HLS 32D testbench failed"; }
tail -n 1 "${TMP}/hls32.run.log"
compare_words 32 262144
HLS_32D_HASH="$(sed -n 's/.*cohort_hash=\([0-9a-f]\{16\}\).*/\1/p' "${TMP}/hls32.run.log" | head -n 1)"
if [[ "${HLS_32D_HASH}" != "${NAT_32D_HASH}" || "${HLS_32D_HASH}" != "2138716f0d0568a7" ]]; then
  gate_fail "32D host parity mismatch: HLS=${HLS_32D_HASH} native=${NAT_32D_HASH} expected=2138716f0d0568a7"
fi
echo "PASS [32D-host-parity] HLS == native x86_64 == 2138716f0d0568a7 (4096/4096 restored, 0 diffs)"

cat > "$TMP/round.cpp" <<'EOF'
#include "clinical_16d_u250.cpp"
#include <limits>
int main(int argc, char **argv) {
    if (argc == 1)
        return qlift_rn(0.5,1) || qlift_rn(-0.5,1) || qlift_rn(1.5,1)!=2 ||
               qlift_rn(-1.5,1)!=-2 || qlift_rn(2.5,1)!=2 || qlift_rn(-2.5,1)!=-2;
    if (argv[1][0]=='d' && std::fesetround(FE_DOWNWARD)) return 2;
    volatile auto invalid = qlift_rn(argv[1][0]=='n' ? std::numeric_limits<double>::quiet_NaN() :
                                    argv[1][0]=='r' ? 0x1p63 : 0.5, 1);
    (void)invalid;
    return 0;
}
EOF
"${CXX_CMD[@]}" -std=c++23 -O2 -ffp-contract=off "$TMP/round.cpp" -o "$TMP/round"
"$TMP/round"
ulimit -c 0
for mode in downward nan range; do
  rc=0
  "$TMP/round" "$mode" || rc=$?
  [[ "$rc" == 134 ]] || gate_fail "expected SIGABRT for $mode, got $rc"
done
echo "PASS [host rounding] six ties and three rejected inputs"
gate_measured_yes
gate_pass "dual_hls=2/2 neg=${neg_ok}/4 parity_16d=${HLS_16D_DIGEST} parity_32d=${HLS_32D_HASH}"
