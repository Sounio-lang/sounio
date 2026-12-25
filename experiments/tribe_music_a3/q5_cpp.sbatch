#!/usr/bin/env bash
#SBATCH --job-name=sato-a3-q5-cpp
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q5/cpp/slurm-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/a3-q5/cpp/slurm-%j.err
#
# ============================================================================
# [Sato] A3 Q5 — Lane C (C++23 loudness and spread twin) Slurm batch job
# Pre-submission predictions (frozen BEFORE running q5 on a3-q5/synthetic/):
#
#   P1 (Runtime / Wall Time):
#     Total Slurm job wall time in [15, 240] s (12-thread q5 execution in
#     [4, 45] s; 1-thread q5 determinism run in [20, 150] s; q5_tests +
#     q5_compare failure checks + refusal checks in [3, 60] s).
#
#   P2 (Memory / MaxRSS):
#     Peak RSS in [1.0, 5.5] GiB (~576 MiB shared TRIBE f64 buffers +
#     6 concurrent GIfTI/clean/align worker buffers ~1.6 GiB + 32-estimator
#     985-edge residual/moment buffers ~350 MiB + glibc per-thread arenas).
#
#   P3 (Thread-count determinism, Section 8 tests & Section 6 schema):
#     - All 6 Section-8 hand-derived tests (a)..(f) pass (exit 0).
#     - 12-thread and 1-thread q5 runs produce byte-identical TSV outputs
#       (identical SHA-256) with 2,616 lines (header + 2,615 data rows).
#     - q5_compare passes self-check (exit 0) and exits 1 on tampered value,
#       missing key in one table, key missing from BOTH tables, duplicate key,
#       NA mismatch, and wrong header.
#
#   P4 (Q4 overlap equivalence on AUD):
#     q5_compare --q4 a3-q5/cpp/results.tsv a3-q4/cpp/results.tsv passes
#     (exit 0) across all 124 overlap keys (E0, ET, N1..N5 {idiff, iself,
#     iothers, p, acc, se} and H6 == G3, H6.se == G3.se across P5, P4, NR5)
#     with global_max_abs_diff <= 1e-12 (limit 1e-9).
#
#   P5 (Synthetic loudness & one-sided spread null behavior, CONTRACT.md §7):
#     - Exactly 39 of 195 non-AUD parcels have inR = 1 (156 have inR = 0),
#       with positive mean responsiveness c_j > 0.05 (from planted shared
#       evoked gain 0.9 in gen_q4).
#     - No planted loudness effect: |H2| = |L - mean(LN)| < 0.015 and
#       |H5 - H6| < 0.005 on AUD across P5, P4, NR5.
#     - No planted non-AUD TRIBE spread: |H7| = |ETo - mean(No)| < 0.015 and
#       |H8 - H6| < 0.005 on AUD across P5, P4, NR5, with |D6|, |D7| < 0.03.
# ============================================================================

set -euo pipefail

Q5_ROOT="/orangefs/training/claude/tribe-music/a3-q5"
Q4_CPP_RESULTS="/orangefs/training/claude/tribe-music/a3-q4/cpp/results.tsv"
OUT_DIR="${Q5_ROOT}/cpp"
BIN_STAGE_DIR="${OUT_DIR}/bin"
MANIFEST_ENV="${BIN_STAGE_DIR}/COMMIT_MANIFEST.env"
INPUT_ROOT="${SATO_Q5_INPUT_ROOT:-${Q5_ROOT}/synthetic}"
REPO_URL="https://github.com/Sounio-lang/sounio.git"

# Contract §9 guard: never touch real data
REAL_ROOT="/orangefs/training/claude/tribe-music"
if [[ "${INPUT_ROOT%/}" == "${REAL_ROOT}" ]]; then
    echo "ERROR: refusing to run synthetic verification job on real data (${INPUT_ROOT})" >&2
    exit 1
fi

echo "696eba8bc5b111068e1358915a5043367c96de0a5670c92489cc29fb7500b1a2  ${Q5_ROOT}/CONTRACT.md" | sha256sum -c -
(cd "${INPUT_ROOT}/a3-q1/loud" && sha256sum -c SHA256SUMS)

if [[ ! -f "${MANIFEST_ENV}" ]]; then
    echo "ERROR: missing staged binary manifest ${MANIFEST_ENV}" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "${MANIFEST_ENV}"

TARGET_COMMIT="${SATO_Q5_CPP_COMMIT:-${MANIFEST_COMMIT}}"
if [[ "${TARGET_COMMIT}" != "${MANIFEST_COMMIT}" ]]; then
    echo "ERROR: commit mismatch between SATO_Q5_CPP_COMMIT (${TARGET_COMMIT}) and manifest (${MANIFEST_COMMIT})" >&2
    exit 1
fi

WORKDIR="/tmp/sato-a3-q5-cpp-${SLURM_JOB_ID}"
trap 'rm -rf "${WORKDIR}"' EXIT
mkdir -p "${WORKDIR}/repo" "${WORKDIR}/bin"

echo "[sato-a3-q5-cpp] job_id=${SLURM_JOB_ID} host=$(hostname) date=$(date -Is)"
echo "[sato-a3-q5-cpp] target_commit=${TARGET_COMMIT}"
echo "[sato-a3-q5-cpp] input_root=${INPUT_ROOT}"
echo "[sato-a3-q5-cpp] workdir=${WORKDIR}"

# 1. Fetch exact commit from origin and check with git rev-parse and git cat-file
git -C "${WORKDIR}/repo" init -q
git -C "${WORKDIR}/repo" remote add origin "${REPO_URL}"
git -C "${WORKDIR}/repo" fetch --depth 1 origin "${TARGET_COMMIT}"
git -C "${WORKDIR}/repo" checkout -q --detach FETCH_HEAD

FETCHED_COMMIT="$(git -C "${WORKDIR}/repo" rev-parse HEAD)"
OBJ_TYPE="$(git -C "${WORKDIR}/repo" cat-file -t "${TARGET_COMMIT}")"
if [[ "${FETCHED_COMMIT}" != "${TARGET_COMMIT}" || "${OBJ_TYPE}" != "commit" ]]; then
    echo "ERROR: fetched commit verification failed (rev-parse=${FETCHED_COMMIT}, type=${OBJ_TYPE})" >&2
    exit 1
fi
git -C "${WORKDIR}/repo" cat-file -p "${TARGET_COMMIT}" | head -n 5

FETCHED_Q5_SHA="$(sha256sum "${WORKDIR}/repo/experiments/tribe_music_a3/q5.cpp" | awk '{print $1}')"
FETCHED_TST_SHA="$(sha256sum "${WORKDIR}/repo/experiments/tribe_music_a3/q5_tests.cpp" | awk '{print $1}')"
FETCHED_CMP_SHA="$(sha256sum "${WORKDIR}/repo/experiments/tribe_music_a3/q5_compare.cpp" | awk '{print $1}')"
if [[ "${FETCHED_Q5_SHA}" != "${Q5_CPP_SHA256}" ]]; then
    echo "ERROR: q5.cpp sha256 mismatch (${FETCHED_Q5_SHA} != ${Q5_CPP_SHA256})" >&2
    exit 1
fi
if [[ "${FETCHED_TST_SHA}" != "${Q5_TESTS_CPP_SHA256}" ]]; then
    echo "ERROR: q5_tests.cpp sha256 mismatch (${FETCHED_TST_SHA} != ${Q5_TESTS_CPP_SHA256})" >&2
    exit 1
fi
if [[ "${FETCHED_CMP_SHA}" != "${Q5_COMPARE_CPP_SHA256}" ]]; then
    echo "ERROR: q5_compare.cpp sha256 mismatch (${FETCHED_CMP_SHA} != ${Q5_COMPARE_CPP_SHA256})" >&2
    exit 1
fi

# 2. Verify and stage the published static binaries a3-q5/cpp/bin/{q5,q5_compare,q5_tests}-<commit>
cp "${BIN_STAGE_DIR}/q5-${TARGET_COMMIT}" "${WORKDIR}/bin/q5"
cp "${BIN_STAGE_DIR}/q5_compare-${TARGET_COMMIT}" "${WORKDIR}/bin/q5_compare"
cp "${BIN_STAGE_DIR}/q5_tests-${TARGET_COMMIT}" "${WORKDIR}/bin/q5_tests"
cp "${BIN_STAGE_DIR}/test_q4_refusals-${TARGET_COMMIT}" "${WORKDIR}/bin/test_q4_refusals"

ACTUAL_Q5_BIN_SHA="$(sha256sum "${WORKDIR}/bin/q5" | awk '{print $1}')"
ACTUAL_CMP_BIN_SHA="$(sha256sum "${WORKDIR}/bin/q5_compare" | awk '{print $1}')"
ACTUAL_TST_BIN_SHA="$(sha256sum "${WORKDIR}/bin/q5_tests" | awk '{print $1}')"
ACTUAL_REF_BIN_SHA="$(sha256sum "${WORKDIR}/bin/test_q4_refusals" | awk '{print $1}')"
if [[ "${ACTUAL_Q5_BIN_SHA}" != "${Q5_BIN_SHA256}" ]]; then
    echo "ERROR: staged q5 binary sha256 mismatch" >&2
    exit 1
fi
if [[ "${ACTUAL_CMP_BIN_SHA}" != "${Q5_COMPARE_BIN_SHA256}" ]]; then
    echo "ERROR: staged q5_compare binary sha256 mismatch" >&2
    exit 1
fi
if [[ "${ACTUAL_TST_BIN_SHA}" != "${Q5_TESTS_BIN_SHA256}" ]]; then
    echo "ERROR: staged q5_tests binary sha256 mismatch" >&2
    exit 1
fi
if [[ "${ACTUAL_REF_BIN_SHA}" != "${REFUSALS_BIN_SHA256}" ]]; then
    echo "ERROR: staged test_q4_refusals binary sha256 mismatch" >&2
    exit 1
fi
chmod +x "${WORKDIR}/bin/q5" "${WORKDIR}/bin/q5_compare" "${WORKDIR}/bin/q5_tests" "${WORKDIR}/bin/test_q4_refusals"

# If node also has g++ + zlib.h, verify clean compilation directly from fetched commit
if command -v g++ >/dev/null 2>&1 && [[ -f /usr/include/zlib.h ]]; then
    echo "[sato-a3-q5-cpp] verifying clean compile on compute node: $(g++ --version | head -n1)"
    g++ -std=c++23 -O2 -ffp-contract=off -pthread -Wall -Wextra -Werror \
        "${WORKDIR}/repo/experiments/tribe_music_a3/q5.cpp" -lz -o "${WORKDIR}/bin/q5_node_check"
    g++ -std=c++23 -O2 -ffp-contract=off -pthread -Wall -Wextra -Werror \
        "${WORKDIR}/repo/experiments/tribe_music_a3/q5_tests.cpp" -lz -o "${WORKDIR}/bin/q5_tests_node_check"
    g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror \
        "${WORKDIR}/repo/experiments/tribe_music_a3/q5_compare.cpp" -o "${WORKDIR}/bin/q5_compare_node_check"
fi

# 3. Run Section 8 hand-derived tests (a)..(f)
echo "[sato-a3-q5-cpp] running Section 8 hand-derived C++23 cases..."
"${WORKDIR}/bin/q5_tests"

# 4. Run Q5 analysis with 12 threads
T0_NS="$(date +%s%N)"
SATO_Q5_THREADS=12 "${WORKDIR}/bin/q5" "${INPUT_ROOT}" "${WORKDIR}/results.tsv"
T1_NS="$(date +%s%N)"
ELAPSED_12T_MS=$(( (T1_NS - T0_NS) / 1000000 ))
echo "[sato-a3-q5-cpp] q5 (12 threads) runtime_ms=${ELAPSED_12T_MS}"

# 5. Run Q5 analysis with 1 thread and verify byte-identical determinism
T2_NS="$(date +%s%N)"
SATO_Q5_THREADS=1 "${WORKDIR}/bin/q5" "${INPUT_ROOT}" "${WORKDIR}/results_1t.tsv" > "${WORKDIR}/run_1t.log"
T3_NS="$(date +%s%N)"
ELAPSED_1T_MS=$(( (T3_NS - T2_NS) / 1000000 ))
SHA_12T="$(sha256sum "${WORKDIR}/results.tsv" | awk '{print $1}')"
SHA_1T="$(sha256sum "${WORKDIR}/results_1t.tsv" | awk '{print $1}')"
echo "[sato-a3-q5-cpp] q5 (1 thread) runtime_ms=${ELAPSED_1T_MS} sha_12t=${SHA_12T} sha_1t=${SHA_1T}"
if [[ "${SHA_12T}" != "${SHA_1T}" ]]; then
    echo "ERROR: thread-count dependence detected (${SHA_12T} != ${SHA_1T})" >&2
    exit 1
fi

# 6. Verify q5_compare Mode 1: self-check, tampered value, missing key in one table,
#    key missing from BOTH tables, duplicate key, NA mismatch, wrong header (BRIEF-C item 3)
echo "[sato-a3-q5-cpp] running q5_compare Mode 1 self-consistency & 2,615-key schema check..."
"${WORKDIR}/bin/q5_compare" "${WORKDIR}/results.tsv" "${WORKDIR}/results.tsv"

expect_cmp_fail() {
    local label="$1"
    shift
    set +e
    "${WORKDIR}/bin/q5_compare" "$@" > "${WORKDIR}/${label}.report" 2>&1
    local rc=$?
    set -e
    echo "[sato-a3-q5-cpp] q5_compare negative test '${label}' rc=${rc}:"
    head -n 3 "${WORKDIR}/${label}.report" || true
    tail -n 2 "${WORKDIR}/${label}.report" || true
    if [[ "${rc}" -ne 1 ]]; then
        echo "ERROR: q5_compare did not exit 1 on '${label}' (got ${rc})" >&2
        exit 1
    fi
}

awk -F'\t' 'BEGIN{OFS="\t"} NR==2{$4 = $4 + 0.000001} {print}' \
    "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_val.tsv"
expect_cmp_fail "tampered_value" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_val.tsv"

awk 'NR != 5' "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_missing_one.tsv"
expect_cmp_fail "missing_key_one_table" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_missing_one.tsv"

awk 'NR != 5' "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_missing_both_a.tsv"
cp "${WORKDIR}/tampered_missing_both_a.tsv" "${WORKDIR}/tampered_missing_both_b.tsv"
expect_cmp_fail "missing_key_both_tables" "${WORKDIR}/tampered_missing_both_a.tsv" "${WORKDIR}/tampered_missing_both_b.tsv"

awk 'NR==2{print; print; next} {print}' "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_dup.tsv"
expect_cmp_fail "duplicate_key" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_dup.tsv"

awk -F'\t' 'BEGIN{OFS="\t"} NR==2{$4 = "NA"} {print}' \
    "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_na.tsv"
expect_cmp_fail "na_mismatch" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_na.tsv"

awk -F'\t' 'BEGIN{OFS="\t"} NR==1{$1="subject"} {print}' \
    "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_hdr.tsv"
expect_cmp_fail "wrong_header" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_hdr.tsv"

# 7. Verify q5_compare Mode 2 (--q4): overlap of Q5 table with a3-q4/cpp/results.tsv (BRIEF-C items 3 & 4)
echo "[sato-a3-q5-cpp] running q5_compare Mode 2 (--q4) against ${Q4_CPP_RESULTS}..."
"${WORKDIR}/bin/q5_compare" --q4 "${WORKDIR}/results.tsv" "${Q4_CPP_RESULTS}"

awk -F'\t' 'BEGIN{OFS="\t"} $1=="P5" && $2=="AUD" && $3=="G3"{$4 = $4 + 0.000001} {print}' \
    "${Q4_CPP_RESULTS}" > "${WORKDIR}/tampered_q4_val.tsv"
expect_cmp_fail "q4_overlap_tampered_value" --q4 "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_q4_val.tsv"

awk -F'\t' '!($1=="P5" && $2=="AUD" && $3=="G3")' \
    "${Q4_CPP_RESULTS}" > "${WORKDIR}/tampered_q4_missing.tsv"
expect_cmp_fail "q4_overlap_missing_key" --q4 "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_q4_missing.tsv"

# 8. Verify inherited Q4 + Amendment 1 data refusal rules on q5
echo "[sato-a3-q5-cpp] running refusal contract checks on q5..."
"${WORKDIR}/bin/test_q4_refusals" "${WORKDIR}/bin/q5" "${INPUT_ROOT}" "${WORKDIR}/refusal_scratch"

# 9. Atomically publish results.tsv to /orangefs/training/claude/tribe-music/a3-q5/cpp/results.tsv
cp "${WORKDIR}/results.tsv" "${OUT_DIR}/results.tsv.tmp.${SLURM_JOB_ID}"
mv "${OUT_DIR}/results.tsv.tmp.${SLURM_JOB_ID}" "${OUT_DIR}/results.tsv"

RESULTS_SHA256="$(sha256sum "${OUT_DIR}/results.tsv" | awk '{print $1}')"
RESULTS_LINES="$(wc -l < "${OUT_DIR}/results.tsv")"
echo "[sato-a3-q5-cpp] published ${OUT_DIR}/results.tsv lines=${RESULTS_LINES} sha256=${RESULTS_SHA256}"

echo "[sato-a3-q5-cpp] === Summary: Contrasts H1..H9, D6, D7 across P5, P4, NR5 ==="
awk -F'\t' '$3 ~ /^(H[1-9]|D[67])(\.se)?$/' "${OUT_DIR}/results.tsv"

echo "[sato-a3-q5-cpp] === Summary: Responsiveness c_j & inR counts (P5, 195 non-AUD parcels) ==="
awk -F'\t' '
    $1=="P5" && $3=="inR" { n_inR += ($4 == 1); tot_inR++ }
    $1=="P5" && $3=="c" {
        if (n_c == 0 || $4+0 < min_c) min_c = $4+0
        if (n_c == 0 || $4+0 > max_c) max_c = $4+0
        sum_c += $4+0; n_c++
    }
    END {
        printf("non_aud_parcels=%d inR_ones=%d c_mean=%.6f c_min=%.6f c_max=%.6f\n",
               tot_inR, n_inR, sum_c / n_c, min_c, max_c)
    }
' "${OUT_DIR}/results.tsv"

echo "[sato-a3-q5-cpp] DONE"
