#!/usr/bin/env bash
#SBATCH --job-name=sato-a3-q1-cpp
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q1/cpp/slurm-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/a3-q1/cpp/slurm-%j.err
#
# ============================================================================
# [Sato] A3 Q1 — Lane C (C++23 independent twin) Slurm batch job
# Pre-submission predictions (frozen BEFORE running on synthetic/ or reading
# synthetic/EXPECTED.md):
#
#   P1 (Runtime / Wall Time):
#     Total Slurm job wall time in [3, 45] s (q1 binary execution in [2, 25] s)
#     on 1 cpu-hpc node with 5 subject worker threads.
#
#   P2 (Memory / MaxRSS):
#     Peak RSS in [2.0, 4.2] GiB (point estimate ~2.9 GiB: ~1.69 GiB for 18
#     shared [20484][615] f64 prediction arrays + ~1.1 GiB across 5 per-subject
#     worker buffers).
#
#   P3 (Synthetic AUD result):
#     - P3a (Tracking & clip-specificity): Across signal-planted subjects in
#       AUD, r > 0.20 with ci_lo > 0 and p < 0.01; clip-specific r_spec > 0.10
#       with p_spec < 0.05.
#     - P3b (Noise ceiling & ratio): AUD nc >= 0.20 so ratio = r / nc is finite
#       (not NA) and lies in (0.0, 1.05].
#     - P3c (Haemodynamic lag peak): AUD lag.0 == r identically, and lag.-10..10
#       peaks within |L| <= 1 s of L = 0 (exceeding all |L| >= 3 s).
#     - P3d (Negative controls C1..C3): In AUD, mismatched-run C1.r, wrong-track
#       C2.r, and index+1 C3.r satisfy |Ck.r| < 0.15 and Ck.r < AUD r.
# ============================================================================

set -euo pipefail

OUT_DIR="/orangefs/training/claude/tribe-music/a3-q1/cpp"
BIN_STAGE_DIR="${OUT_DIR}/bin"
MANIFEST_ENV="${BIN_STAGE_DIR}/COMMIT_MANIFEST.env"
INPUT_ROOT="${SATO_Q1_INPUT_ROOT:-/orangefs/training/claude/tribe-music/a3-q1/synthetic}"
REPO_URL="https://github.com/Sounio-lang/sounio.git"

# Safety guard per BRIEF-C.md: never run on real empirical root unless explicitly unlocked
REAL_ROOT="/orangefs/training/claude/tribe-music"
if [[ "${INPUT_ROOT%/}" == "${REAL_ROOT}" && "${SATO_ALLOW_REAL_DATA:-0}" != "1" ]]; then
    echo "ERROR: refusing to run on real data (${INPUT_ROOT}) during synthetic gate" >&2
    exit 1
fi

if [[ ! -f "${MANIFEST_ENV}" ]]; then
    echo "ERROR: missing staged binary manifest ${MANIFEST_ENV}" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "${MANIFEST_ENV}"

TARGET_COMMIT="${SATO_Q1_CPP_COMMIT:-${MANIFEST_COMMIT}}"
if [[ "${TARGET_COMMIT}" != "${MANIFEST_COMMIT}" ]]; then
    echo "ERROR: commit mismatch between SATO_Q1_CPP_COMMIT (${TARGET_COMMIT}) and manifest (${MANIFEST_COMMIT})" >&2
    exit 1
fi

WORKDIR="/tmp/sato-a3-q1-cpp-${SLURM_JOB_ID}"
trap 'rm -rf "${WORKDIR}"' EXIT
mkdir -p "${WORKDIR}/repo" "${WORKDIR}/bin"

echo "[sato-a3-q1-cpp] job_id=${SLURM_JOB_ID} host=$(hostname) date=$(date -Is)"
echo "[sato-a3-q1-cpp] target_commit=${TARGET_COMMIT}"
echo "[sato-a3-q1-cpp] input_root=${INPUT_ROOT}"
echo "[sato-a3-q1-cpp] workdir=${WORKDIR}"

# 1. Fetch exact commit from origin into local /tmp workdir and verify source hashes
git -C "${WORKDIR}/repo" init -q
git -C "${WORKDIR}/repo" remote add origin "${REPO_URL}"
git -C "${WORKDIR}/repo" fetch --depth 1 origin "${TARGET_COMMIT}"
git -C "${WORKDIR}/repo" checkout -q --detach FETCH_HEAD

FETCHED_COMMIT="$(git -C "${WORKDIR}/repo" rev-parse HEAD)"
if [[ "${FETCHED_COMMIT}" != "${TARGET_COMMIT}" ]]; then
    echo "ERROR: fetched commit ${FETCHED_COMMIT} != ${TARGET_COMMIT}" >&2
    exit 1
fi

FETCHED_Q1_SRC_SHA="$(sha256sum "${WORKDIR}/repo/experiments/tribe_music_a3/q1.cpp" | awk '{print $1}')"
FETCHED_CMP_SRC_SHA="$(sha256sum "${WORKDIR}/repo/experiments/tribe_music_a3/compare.cpp" | awk '{print $1}')"
if [[ "${FETCHED_Q1_SRC_SHA}" != "${Q1_CPP_SHA256}" ]]; then
    echo "ERROR: q1.cpp sha256 mismatch (${FETCHED_Q1_SRC_SHA} != ${Q1_CPP_SHA256})" >&2
    exit 1
fi
if [[ "${FETCHED_CMP_SRC_SHA}" != "${COMPARE_CPP_SHA256}" ]]; then
    echo "ERROR: compare.cpp sha256 mismatch (${FETCHED_CMP_SRC_SHA} != ${COMPARE_CPP_SHA256})" >&2
    exit 1
fi

# 2. Materialize binaries (compile locally if g++ exists with zlib, else verify staged static binaries built on t560)
if command -v g++ >/dev/null 2>&1 && [[ -f /usr/include/zlib.h ]]; then
    echo "[sato-a3-q1-cpp] compiling from fetched commit with node g++: $(g++ --version | head -n1)"
    g++ -std=c++23 -O2 -ffp-contract=off -pthread -Wall -Wextra -Werror \
        "${WORKDIR}/repo/experiments/tribe_music_a3/q1.cpp" -lz -o "${WORKDIR}/bin/q1"
    g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror \
        "${WORKDIR}/repo/experiments/tribe_music_a3/compare.cpp" -o "${WORKDIR}/bin/compare"
else
    echo "[sato-a3-q1-cpp] no g++/zlib on worker node; using sha256-verified static binaries built on t560 (${COMPILER_INFO})"
    cp "${BIN_STAGE_DIR}/q1-${TARGET_COMMIT}" "${WORKDIR}/bin/q1"
    cp "${BIN_STAGE_DIR}/compare-${TARGET_COMMIT}" "${WORKDIR}/bin/compare"
    ACTUAL_Q1_BIN_SHA="$(sha256sum "${WORKDIR}/bin/q1" | awk '{print $1}')"
    ACTUAL_CMP_BIN_SHA="$(sha256sum "${WORKDIR}/bin/compare" | awk '{print $1}')"
    if [[ "${ACTUAL_Q1_BIN_SHA}" != "${Q1_BIN_SHA256}" ]]; then
        echo "ERROR: staged q1 binary sha256 mismatch" >&2
        exit 1
    fi
    if [[ "${ACTUAL_CMP_BIN_SHA}" != "${COMPARE_BIN_SHA256}" ]]; then
        echo "ERROR: staged compare binary sha256 mismatch" >&2
        exit 1
    fi
    chmod +x "${WORKDIR}/bin/q1" "${WORKDIR}/bin/compare"
fi

# 3. Run Q1 analysis on synthetic/ into $WORKDIR/results.tsv
T0_NS="$(date +%s%N)"
"${WORKDIR}/bin/q1" "${INPUT_ROOT}" "${WORKDIR}/results.tsv"
T1_NS="$(date +%s%N)"
ELAPSED_MS=$(( (T1_NS - T0_NS) / 1000000 ))
echo "[sato-a3-q1-cpp] q1 runtime_ms=${ELAPSED_MS}"

# 4. Verify compare.cpp passes on identical TSV and fails (exit 1) on tampered TSVs
echo "[sato-a3-q1-cpp] running compare self-consistency check..."
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/results.tsv"

echo "[sato-a3-q1-cpp] running compare tampered-value failure test (>1e-9 perturbation)..."
awk -F'\t' 'BEGIN{OFS="\t"} NR==2{$4 = $4 + 0.000001} {print}' \
    "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_val.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_val.tsv" > "${WORKDIR}/tampered_val.report" 2>&1
RC_VAL=$?
set -e
cat "${WORKDIR}/tampered_val.report"
if [[ "${RC_VAL}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on tampered value (got ${RC_VAL})" >&2
    exit 1
fi

echo "[sato-a3-q1-cpp] running compare tampered-missing-key failure test..."
awk 'NR != 5' "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_missing.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_missing.tsv" > "${WORKDIR}/tampered_missing.report" 2>&1
RC_MIS=$?
set -e
tail -n 5 "${WORKDIR}/tampered_missing.report"
if [[ "${RC_MIS}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on missing-key tampered file (got ${RC_MIS})" >&2
    exit 1
fi
echo "[sato-a3-q1-cpp] tampered-file checks verified (exit 1 on both value perturbation and missing key)"

# 5. Atomically publish results.tsv to /orangefs/training/claude/tribe-music/a3-q1/cpp/results.tsv
cp "${WORKDIR}/results.tsv" "${OUT_DIR}/results.tsv.tmp.${SLURM_JOB_ID}"
mv "${OUT_DIR}/results.tsv.tmp.${SLURM_JOB_ID}" "${OUT_DIR}/results.tsv"

RESULTS_SHA256="$(sha256sum "${OUT_DIR}/results.tsv" | awk '{print $1}')"
RESULTS_LINES="$(wc -l < "${OUT_DIR}/results.tsv")"
echo "[sato-a3-q1-cpp] published ${OUT_DIR}/results.tsv lines=${RESULTS_LINES} sha256=${RESULTS_SHA256}"

echo "[sato-a3-q1-cpp] AUD summary rows:"
awk -F'\t' '$2 == "AUD" && ($3 == "r" || $3 == "r_spec" || $3 == "nc" || $3 == "ratio" || $3 == "p" || $3 == "p_spec" || $3 == "lag.0" || $3 == "C1.r" || $3 == "C2.r" || $3 == "C3.r" || $3 == "C4.r")' "${OUT_DIR}/results.tsv"

echo "[sato-a3-q1-cpp] DONE"
