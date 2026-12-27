#!/usr/bin/env bash
#SBATCH --job-name=sato-a3-q4-cpp
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q4/cpp/slurm-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/a3-q4/cpp/slurm-%j.err
#
# ============================================================================
# [Sato] A3 Q4 — Lane C (C++23 residual fingerprinting twin) Slurm batch job
# Pre-submission predictions (frozen BEFORE running q4 on synthetic/):
#
#   P1 (Runtime / Wall Time):
#     Total Slurm job wall time in [8, 120] s (12-thread q4 execution in
#     [2, 45] s; 1-thread determinism run + refusal checks in [4, 70] s).
#
#   P2 (Memory / MaxRSS):
#     Peak RSS in [1.2, 6.0] GiB (~576 MiB shared prediction f64 buffers +
#     6 concurrent GIfTI/clean/align worker buffers ~1.6 GiB + bootstrap
#     clip-moment buffers ~220 MiB + glibc per-thread arenas).
#
#   P3 (Thread-count determinism & output schema):
#     12-thread and 1-thread executions produce byte-identical TSV outputs
#     (identical SHA-256) with 2,189 lines (header + 2,188 data rows).
#
#   P4 (Amendment 1 constant-vertex & NR rank):
#     sub-002 run-03 logs n_const=(L:1,R:0), all other 29 subject-runs log
#     n_const=(L:0,R:0), and all 30 subject-runs log nr_rank=16.
#
#   P5 (Pre-registered EXPECTED.md contrast signs in P5):
#     In both AUD and ALL: G1 > 0, G2 > 0, G3 > 0, G4 < 0, and G5 > 0.
#
#   P6 (Motion-leakage removal in NR5 & Subject 5 evoked scaling in hs.*):
#     - NR5 ALL ED.idiff > P5 ALL ED.idiff (16-col NR removes planted motion
#       confounds that remain in DT).
#     - In P5 AUD, mean(hs.5.A0..A3) < 0.5 * mean(hs.1..4.A0..A3) (planted
#       alpha_5 = 0.3), and |hs.S.h| < 0.20 for S = 1..5 (zero planted decay).
# ============================================================================

set -euo pipefail

Q4_ROOT="/orangefs/training/claude/tribe-music/a3-q4"
OUT_DIR="${Q4_ROOT}/cpp"
BIN_STAGE_DIR="${OUT_DIR}/bin"
MANIFEST_ENV="${BIN_STAGE_DIR}/COMMIT_MANIFEST.env"
INPUT_ROOT="${SATO_Q4_INPUT_ROOT:-${Q4_ROOT}/synthetic}"
REPO_URL="https://github.com/Sounio-lang/sounio.git"

# Contract §9 guard: never touch real data
REAL_ROOT="/orangefs/training/claude/tribe-music"
if [[ "${INPUT_ROOT%/}" == "${REAL_ROOT}" && "${SATO_ALLOW_REAL_DATA:-0}" != "1" ]]; then
    echo "ERROR: refusing to run on real data (${INPUT_ROOT})" >&2
    exit 1
fi

if [[ ! -f "${INPUT_ROOT}/READY" ]]; then
    echo "ERROR: synthetic input tree ${INPUT_ROOT} is missing READY sentinel" >&2
    exit 1
fi

if [[ ! -f "${MANIFEST_ENV}" ]]; then
    echo "ERROR: missing staged binary manifest ${MANIFEST_ENV}" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "${MANIFEST_ENV}"

TARGET_COMMIT="${SATO_Q4_CPP_COMMIT:-${MANIFEST_COMMIT}}"
if [[ "${TARGET_COMMIT}" != "${MANIFEST_COMMIT}" ]]; then
    echo "ERROR: commit mismatch between SATO_Q4_CPP_COMMIT (${TARGET_COMMIT}) and manifest (${MANIFEST_COMMIT})" >&2
    exit 1
fi

WORKDIR="/tmp/sato-a3-q4-cpp-${SLURM_JOB_ID}"
trap 'rm -rf "${WORKDIR}"' EXIT
mkdir -p "${WORKDIR}/repo" "${WORKDIR}/bin"

echo "[sato-a3-q4-cpp] job_id=${SLURM_JOB_ID} host=$(hostname) date=$(date -Is)"
echo "[sato-a3-q4-cpp] target_commit=${TARGET_COMMIT}"
echo "[sato-a3-q4-cpp] input_root=${INPUT_ROOT}"
echo "[sato-a3-q4-cpp] workdir=${WORKDIR}"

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

FETCHED_Q4_SHA="$(sha256sum "${WORKDIR}/repo/experiments/tribe_music_a3/q4.cpp" | awk '{print $1}')"
FETCHED_CMP_SHA="$(sha256sum "${WORKDIR}/repo/experiments/tribe_music_a3/compare.cpp" | awk '{print $1}')"
FETCHED_REF_SHA="$(sha256sum "${WORKDIR}/repo/experiments/tribe_music_a3/test_q4_refusals.cpp" | awk '{print $1}')"
if [[ "${FETCHED_Q4_SHA}" != "${Q4_CPP_SHA256}" ]]; then
    echo "ERROR: q4.cpp sha256 mismatch (${FETCHED_Q4_SHA} != ${Q4_CPP_SHA256})" >&2
    exit 1
fi
if [[ "${FETCHED_CMP_SHA}" != "${COMPARE_CPP_SHA256}" ]]; then
    echo "ERROR: compare.cpp sha256 mismatch (${FETCHED_CMP_SHA} != ${COMPARE_CPP_SHA256})" >&2
    exit 1
fi
if [[ "${FETCHED_REF_SHA}" != "${REFUSALS_CPP_SHA256}" ]]; then
    echo "ERROR: test_q4_refusals.cpp sha256 mismatch (${FETCHED_REF_SHA} != ${REFUSALS_CPP_SHA256})" >&2
    exit 1
fi

# 2. Materialize binaries (compile from fetched commit if g++ + zlib.h present, else sha256-verified static binaries)
if command -v g++ >/dev/null 2>&1 && [[ -f /usr/include/zlib.h ]]; then
    echo "[sato-a3-q4-cpp] compiling from fetched commit with node g++: $(g++ --version | head -n1)"
    g++ -std=c++23 -O2 -ffp-contract=off -pthread -Wall -Wextra -Werror \
        "${WORKDIR}/repo/experiments/tribe_music_a3/q4.cpp" -lz -o "${WORKDIR}/bin/q4"
    g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror \
        "${WORKDIR}/repo/experiments/tribe_music_a3/compare.cpp" -o "${WORKDIR}/bin/compare"
    g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror \
        "${WORKDIR}/repo/experiments/tribe_music_a3/test_q4_refusals.cpp" -lz -o "${WORKDIR}/bin/test_q4_refusals"
else
    echo "[sato-a3-q4-cpp] using sha256-verified static binaries built on t560 (${COMPILER_INFO})"
    cp "${BIN_STAGE_DIR}/q4-${TARGET_COMMIT}" "${WORKDIR}/bin/q4"
    cp "${BIN_STAGE_DIR}/compare-${TARGET_COMMIT}" "${WORKDIR}/bin/compare"
    cp "${BIN_STAGE_DIR}/test_q4_refusals-${TARGET_COMMIT}" "${WORKDIR}/bin/test_q4_refusals"
    ACTUAL_Q4_BIN_SHA="$(sha256sum "${WORKDIR}/bin/q4" | awk '{print $1}')"
    ACTUAL_CMP_BIN_SHA="$(sha256sum "${WORKDIR}/bin/compare" | awk '{print $1}')"
    ACTUAL_REF_BIN_SHA="$(sha256sum "${WORKDIR}/bin/test_q4_refusals" | awk '{print $1}')"
    if [[ "${ACTUAL_Q4_BIN_SHA}" != "${Q4_BIN_SHA256}" ]]; then
        echo "ERROR: staged q4 binary sha256 mismatch" >&2
        exit 1
    fi
    if [[ "${ACTUAL_CMP_BIN_SHA}" != "${COMPARE_BIN_SHA256}" ]]; then
        echo "ERROR: staged compare binary sha256 mismatch" >&2
        exit 1
    fi
    if [[ "${ACTUAL_REF_BIN_SHA}" != "${REFUSALS_BIN_SHA256}" ]]; then
        echo "ERROR: staged test_q4_refusals binary sha256 mismatch" >&2
        exit 1
    fi
    chmod +x "${WORKDIR}/bin/q4" "${WORKDIR}/bin/compare" "${WORKDIR}/bin/test_q4_refusals"
fi

# 3. Run Q4 analysis with 12 threads
T0_NS="$(date +%s%N)"
SATO_Q4_THREADS=12 "${WORKDIR}/bin/q4" "${INPUT_ROOT}" "${WORKDIR}/results.tsv"
T1_NS="$(date +%s%N)"
ELAPSED_12T_MS=$(( (T1_NS - T0_NS) / 1000000 ))
echo "[sato-a3-q4-cpp] q4 (12 threads) runtime_ms=${ELAPSED_12T_MS}"

# 4. Run Q4 analysis with 1 thread and verify byte-identical determinism
T2_NS="$(date +%s%N)"
SATO_Q4_THREADS=1 "${WORKDIR}/bin/q4" "${INPUT_ROOT}" "${WORKDIR}/results_1t.tsv" > "${WORKDIR}/run_1t.log"
T3_NS="$(date +%s%N)"
ELAPSED_1T_MS=$(( (T3_NS - T2_NS) / 1000000 ))
SHA_12T="$(sha256sum "${WORKDIR}/results.tsv" | awk '{print $1}')"
SHA_1T="$(sha256sum "${WORKDIR}/results_1t.tsv" | awk '{print $1}')"
echo "[sato-a3-q4-cpp] q4 (1 thread) runtime_ms=${ELAPSED_1T_MS} sha_12t=${SHA_12T} sha_1t=${SHA_1T}"
if [[ "${SHA_12T}" != "${SHA_1T}" ]]; then
    echo "ERROR: thread-count dependence detected (${SHA_12T} != ${SHA_1T})" >&2
    exit 1
fi

# 5. Verify compare.cpp self-check, tampered-value failure, and missing-key failure (BRIEF-C item 3)
echo "[sato-a3-q4-cpp] running compare self-consistency check..."
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/results.tsv"

echo "[sato-a3-q4-cpp] running compare tampered-value failure test (>1e-9 perturbation)..."
awk -F'\t' 'BEGIN{OFS="\t"} NR==2{$4 = $4 + 0.000001} {print}' \
    "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_val.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_val.tsv" > "${WORKDIR}/tampered_val.report" 2>&1
RC_VAL=$?
set -e
tail -n 6 "${WORKDIR}/tampered_val.report"
if [[ "${RC_VAL}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on tampered value (got ${RC_VAL})" >&2
    exit 1
fi

echo "[sato-a3-q4-cpp] running compare tampered-missing-key failure test..."
awk 'NR != 5' "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_missing.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_missing.tsv" > "${WORKDIR}/tampered_missing.report" 2>&1
RC_MIS=$?
set -e
head -n 3 "${WORKDIR}/tampered_missing.report"
tail -n 3 "${WORKDIR}/tampered_missing.report"
if [[ "${RC_MIS}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on missing-key tampered file (got ${RC_MIS})" >&2
    exit 1
fi

echo "[sato-a3-q4-cpp] running compare wrong-header failure test..."
awk -F'\t' 'BEGIN{OFS="\t"} NR==1{$1="subject"} {print}' \
    "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_hdr.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_hdr.tsv" > "${WORKDIR}/tampered_hdr.report" 2>&1
RC_HDR=$?
set -e
cat "${WORKDIR}/tampered_hdr.report"
if [[ "${RC_HDR}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on wrong header (got ${RC_HDR})" >&2
    exit 1
fi
echo "[sato-a3-q4-cpp] compare checks verified (exit 0 identical; exit 1 on tampered value, missing key, and wrong header)"

# 5b. Verify refusal rules (non-finite GIfTI, varying raw vertex with zero NR residual variance, empty parcel P015)
echo "[sato-a3-q4-cpp] running refusal contract checks..."
"${WORKDIR}/bin/test_q4_refusals" "${WORKDIR}/bin/q4" "${INPUT_ROOT}" "${WORKDIR}/refusal_scratch"

# 6. Atomically publish results.tsv to /orangefs/training/claude/tribe-music/a3-q4/cpp/results.tsv
cp "${WORKDIR}/results.tsv" "${OUT_DIR}/results.tsv.tmp.${SLURM_JOB_ID}"
mv "${OUT_DIR}/results.tsv.tmp.${SLURM_JOB_ID}" "${OUT_DIR}/results.tsv"

RESULTS_SHA256="$(sha256sum "${OUT_DIR}/results.tsv" | awk '{print $1}')"
RESULTS_LINES="$(wc -l < "${OUT_DIR}/results.tsv")"
echo "[sato-a3-q4-cpp] published ${OUT_DIR}/results.tsv lines=${RESULTS_LINES} sha256=${RESULTS_SHA256}"

echo "[sato-a3-q4-cpp] === Summary: Contrasts G1..G5 (ALL & AUD across P5, P4, NR5) ==="
awk -F'\t' '($2 == "ALL" || $2 == "AUD") && ($3 ~ /^G[1-5]$/ || $3 ~ /^G[1-5]\.se$/ || $3 ~ /^(E0|ET|EL|ED)\.idiff$/)' "${OUT_DIR}/results.tsv"

echo "[sato-a3-q4-cpp] === Summary: P5 ALL Bias Correction & Features ==="
awk -F'\t' '$1 == "P5" && $2 == "ALL" && ($3 ~ /^feat\./ || $3 ~ /^EL\.(corrected|in_range)$/)' "${OUT_DIR}/results.tsv"

echo "[sato-a3-q4-cpp] === Summary: P5 AUD Habituation ==="
awk -F'\t' '$1 == "P5" && $2 == "AUD" && ($3 ~ /^h[si]\./)' "${OUT_DIR}/results.tsv"

echo "[sato-a3-q4-cpp] DONE"
