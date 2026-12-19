#!/usr/bin/env bash
#SBATCH --job-name=sato-a3-g0low-cpp
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:50:00
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-g0low/cpp/slurm-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/a3-g0low/cpp/slurm-%j.err
#
# ============================================================================
# [Sato] A3: low-signal gate — Lane C (C++23) Full 24x200 Simulation & VC Gate
#
# Pre-submission predictions for the full run (frozen AFTER 2-replicate per
# cell calibration jobs 43394 on r740 and 43446 on r770, and BEFORE submitting
# the full 200-replicate run, per CONTRACT.md §7):
#
#   Calibration basis (job 43446, 8-way register-blocked g0low, 16 CPUs):
#     - 2 replicates/cell (48 rows): sim2_16t = 7.962 s, sim2_1t = 59.733 s
#     - vc mode on a3-q4/synthetic: vc_16t = 6.780 s, vc_1t = 22.711 s
#     - sacct MaxRSS = 3,373,312 KiB (3.217 GiB; 3.234 GiB on r740 in 43394)
#
#   P1 (Full-Run Wall Time):
#     - 16-thread full simulation (24 cells x 200 replicates = 4,800 rows):
#       in [320, 1300] s (~380-650 s on r770 Granite Rapids; ~650-1250 s on
#       r740 / r740b / dl380 Cascade Lake).
#     - Total Slurm job wall time (full 4,800-row sim + 1-rep 16t/1t worker
#       determinism check + vc mode 16t/1t on a3-q4/synthetic + comparator
#       self/negative tests + median report): in [360, 1500] s (6 to 25 min).
#
#   P2 (Full-Run Memory / MaxRSS):
#     - Peak Slurm job MaxRSS in [2.5, 4.5] GiB (point estimate ~3.25 GiB,
#       governed by the 6 concurrent GIfTI surface workers in vc mode; full
#       4,800-row simulation uses ~0.9-1.2 GiB across 16 worker threads).
#
#   P3 (Output Schema, Sorting & Worker-Count Independence):
#     - cpp/results.tsv has exactly 4,801 lines (header + 4,800 rows) and
#       33 tab-separated columns sorted strictly by (cell, rep).
#     - 16-thread and 1-thread runs on rep=0 (24 rows) are byte-identical, and
#       every rep=0 row of the 16-thread 200-rep results.tsv matches the
#       1-thread run identically (0 byte diff).
#     - cpp/vc-synthetic.tsv has 21 lines (header + 20 rows), with 16-thread
#       and 1-thread executions producing identical SHA-256
#       (9804759104ad3829a3b7dbc52b306333c1d8a97e9a67c545bed34b9ba6897960).
#
#   P4 (Comparator Contract — BRIEF-C):
#     - compare exits 0 on identical results.tsv and vc-synthetic.tsv, and
#       exits 1 on tampered value (+1e-6), missing row, NA mismatch, and
#       wrong header.
# ============================================================================

set -euo pipefail

G0LOW_ROOT="/orangefs/training/claude/tribe-music/a3-g0low"
Q4_SYNTH="/orangefs/training/claude/tribe-music/a3-q4/synthetic"
OUT_DIR="${G0LOW_ROOT}/cpp"
BIN_STAGE_DIR="${OUT_DIR}/bin"
MANIFEST_ENV="${BIN_STAGE_DIR}/COMMIT_MANIFEST.env"
REPO_URL="https://github.com/Sounio-lang/sounio.git"

# Contract §7 & Q4 §9 guard: never touch real data
REAL_ROOT="/orangefs/training/claude/tribe-music"
VC_INPUT="${SATO_VC_INPUT_ROOT:-${Q4_SYNTH}}"
if [[ "${VC_INPUT%/}" == "${REAL_ROOT}" && "${SATO_ALLOW_REAL_DATA:-0}" != "1" ]]; then
    echo "ERROR: refusing to run vc mode on real data (${VC_INPUT})" >&2
    exit 1
fi
if [[ ! -f "${VC_INPUT}/READY" ]]; then
    echo "ERROR: synthetic Q4 input tree ${VC_INPUT} is missing READY sentinel" >&2
    exit 1
fi
if [[ ! -f "${MANIFEST_ENV}" ]]; then
    echo "ERROR: missing staged binary manifest ${MANIFEST_ENV}" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "${MANIFEST_ENV}"

TARGET_COMMIT="${SATO_G0LOW_CPP_COMMIT:-${MANIFEST_COMMIT}}"
if [[ "${TARGET_COMMIT}" != "${MANIFEST_COMMIT}" ]]; then
    echo "ERROR: commit mismatch (${TARGET_COMMIT} != ${MANIFEST_COMMIT})" >&2
    exit 1
fi

WORKDIR="/tmp/sato-a3-g0low-cpp-${SLURM_JOB_ID}"
trap 'rm -rf "${WORKDIR}"' EXIT
mkdir -p "${WORKDIR}/repo" "${WORKDIR}/bin"

echo "[sato-a3-g0low-cpp] job_id=${SLURM_JOB_ID} host=$(hostname) date=$(date -Is)"
echo "[sato-a3-g0low-cpp] target_commit=${TARGET_COMMIT}"
echo "[sato-a3-g0low-cpp] vc_input=${VC_INPUT}"
echo "[sato-a3-g0low-cpp] workdir=${WORKDIR}"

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
git -C "${WORKDIR}/repo" cat-file -p "${TARGET_COMMIT}" | head -n 6

FETCHED_G0LOW_SHA="$(sha256sum "${WORKDIR}/repo/experiments/tribe_music_a3/g0low.cpp" | awk '{print $1}')"
FETCHED_CMP_SHA="$(sha256sum "${WORKDIR}/repo/experiments/tribe_music_a3/g0low_compare.cpp" | awk '{print $1}')"
if [[ "${FETCHED_G0LOW_SHA}" != "${G0LOW_CPP_SHA256}" ]]; then
    echo "ERROR: g0low.cpp sha256 mismatch (${FETCHED_G0LOW_SHA} != ${G0LOW_CPP_SHA256})" >&2
    exit 1
fi
if [[ "${FETCHED_CMP_SHA}" != "${COMPARE_CPP_SHA256}" ]]; then
    echo "ERROR: g0low_compare.cpp sha256 mismatch (${FETCHED_CMP_SHA} != ${COMPARE_CPP_SHA256})" >&2
    exit 1
fi

# 2. Materialize & SHA-256 verify the published static binaries
cp "${BIN_STAGE_DIR}/g0low-${TARGET_COMMIT}" "${WORKDIR}/bin/g0low"
cp "${BIN_STAGE_DIR}/compare-${TARGET_COMMIT}" "${WORKDIR}/bin/compare"
ACTUAL_G0LOW_BIN_SHA="$(sha256sum "${WORKDIR}/bin/g0low" | awk '{print $1}')"
ACTUAL_CMP_BIN_SHA="$(sha256sum "${WORKDIR}/bin/compare" | awk '{print $1}')"
if [[ "${ACTUAL_G0LOW_BIN_SHA}" != "${G0LOW_BIN_SHA256}" ]]; then
    echo "ERROR: staged g0low static binary sha256 mismatch" >&2
    exit 1
fi
if [[ "${ACTUAL_CMP_BIN_SHA}" != "${COMPARE_BIN_SHA256}" ]]; then
    echo "ERROR: staged compare static binary sha256 mismatch" >&2
    exit 1
fi
chmod +x "${WORKDIR}/bin/g0low" "${WORKDIR}/bin/compare"

# If g++ + zlib.h are also present on the worker node, compile a fresh node binary and verify vc agreement
if command -v g++ >/dev/null 2>&1 && [[ -f /usr/include/zlib.h ]]; then
    echo "[sato-a3-g0low-cpp] node g++ available ($(g++ --version | head -n1)); compiling cross-check binary"
    g++ -std=c++23 -O2 -ffp-contract=off -pthread -Wall -Wextra -Werror \
        "${WORKDIR}/repo/experiments/tribe_music_a3/g0low.cpp" -lz -o "${WORKDIR}/bin/g0low_node"
    SATO_G0LOW_THREADS=16 "${WORKDIR}/bin/g0low_node" vc "${VC_INPUT}" "${WORKDIR}/vc_node.tsv" > "${WORKDIR}/vc_node.log"
fi

# 3. Full 24 x 200 = 4,800 replicate simulation with 16 threads
T0_NS="$(date +%s%N)"
SATO_G0LOW_THREADS=16 "${WORKDIR}/bin/g0low" "${WORKDIR}/results.tsv" 200
T1_NS="$(date +%s%N)"
FULL_SIM_16T_MS=$(( (T1_NS - T0_NS) / 1000000 ))
RESULTS_LINES="$(wc -l < "${WORKDIR}/results.tsv")"
RESULTS_COLS="$(awk -F'\t' 'NR==1{print NF}' "${WORKDIR}/results.tsv")"
echo "[sato-a3-g0low-cpp] full_sim_16t_ms=${FULL_SIM_16T_MS} lines=${RESULTS_LINES} cols=${RESULTS_COLS}"
if [[ "${RESULTS_LINES}" -ne 4801 || "${RESULTS_COLS}" -ne 33 ]]; then
    echo "ERROR: unexpected results.tsv dimensions (lines=${RESULTS_LINES}, cols=${RESULTS_COLS})" >&2
    exit 1
fi

# 4. Worker-count independence check: 1-thread run on rep=0 (24 cells) vs extracted rep=0 rows of 16-thread full run
T2_NS="$(date +%s%N)"
SATO_G0LOW_THREADS=1 "${WORKDIR}/bin/g0low" "${WORKDIR}/sim1_1t.tsv" 1 > "${WORKDIR}/sim1_1t.log"
T3_NS="$(date +%s%N)"
SIM1_1T_MS=$(( (T3_NS - T2_NS) / 1000000 ))
awk -F'\t' 'NR==1 || $2 == "0"' "${WORKDIR}/results.tsv" > "${WORKDIR}/results_rep0_from_16t.tsv"
SHA_REP0_16T="$(sha256sum "${WORKDIR}/results_rep0_from_16t.tsv" | awk '{print $1}')"
SHA_REP0_1T="$(sha256sum "${WORKDIR}/sim1_1t.tsv" | awk '{print $1}')"
echo "[sato-a3-g0low-cpp] sim1_1t_ms=${SIM1_1T_MS} sha_rep0_16t=${SHA_REP0_16T} sha_rep0_1t=${SHA_REP0_1T}"
if [[ "${SHA_REP0_16T}" != "${SHA_REP0_1T}" ]]; then
    echo "ERROR: worker-count dependence detected on rep=0 slice" >&2
    exit 1
fi

# 5. Variance mode (vc) on ../a3-q4/synthetic/ with 16 threads and 1 thread
T4_NS="$(date +%s%N)"
SATO_G0LOW_THREADS=16 "${WORKDIR}/bin/g0low" vc "${VC_INPUT}" "${WORKDIR}/vc-synthetic.tsv"
T5_NS="$(date +%s%N)"
VC_16T_MS=$(( (T5_NS - T4_NS) / 1000000 ))

T6_NS="$(date +%s%N)"
SATO_G0LOW_THREADS=1 "${WORKDIR}/bin/g0low" vc "${VC_INPUT}" "${WORKDIR}/vc_1t.tsv" > "${WORKDIR}/vc_1t.log"
T7_NS="$(date +%s%N)"
VC_1T_MS=$(( (T7_NS - T6_NS) / 1000000 ))

SHA_VC_16T="$(sha256sum "${WORKDIR}/vc-synthetic.tsv" | awk '{print $1}')"
SHA_VC_1T="$(sha256sum "${WORKDIR}/vc_1t.tsv" | awk '{print $1}')"
VC_LINES="$(wc -l < "${WORKDIR}/vc-synthetic.tsv")"
echo "[sato-a3-g0low-cpp] vc_16t_ms=${VC_16T_MS} vc_1t_ms=${VC_1T_MS} lines=${VC_LINES} sha_16t=${SHA_VC_16T} sha_1t=${SHA_VC_1T}"
if [[ "${SHA_VC_16T}" != "${SHA_VC_1T}" || "${VC_LINES}" -ne 21 ]]; then
    echo "ERROR: vc mode determinism or line-count check failed" >&2
    exit 1
fi
if [[ -f "${WORKDIR}/vc_node.tsv" ]]; then
    "${WORKDIR}/bin/compare" "${WORKDIR}/vc-synthetic.tsv" "${WORKDIR}/vc_node.tsv"
fi

# 6. Comparator verification (self-consistency, tampered value, missing row, NA mismatch, wrong header)
echo "[sato-a3-g0low-cpp] running compare self-consistency checks..."
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/results.tsv"
"${WORKDIR}/bin/compare" "${WORKDIR}/vc-synthetic.tsv" "${WORKDIR}/vc-synthetic.tsv"

echo "[sato-a3-g0low-cpp] running compare tampered-value failure test (+1e-6 on row 2)..."
awk -F'\t' 'BEGIN{OFS="\t"} NR==2{$5 = $5 + 0.000001} {print}' \
    "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_val.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_val.tsv" > "${WORKDIR}/tampered_val.report" 2>&1
RC_VAL=$?
set -e
tail -n 4 "${WORKDIR}/tampered_val.report"
if [[ "${RC_VAL}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on tampered value (got ${RC_VAL})" >&2
    exit 1
fi

echo "[sato-a3-g0low-cpp] running compare missing-row failure test (row 42 removed)..."
awk 'NR != 42' "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_missing.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_missing.tsv" > "${WORKDIR}/tampered_missing.report" 2>&1
RC_MIS=$?
set -e
head -n 2 "${WORKDIR}/tampered_missing.report"
tail -n 2 "${WORKDIR}/tampered_missing.report"
if [[ "${RC_MIS}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on missing row (got ${RC_MIS})" >&2
    exit 1
fi

echo "[sato-a3-g0low-cpp] running compare NA-mismatch failure test..."
awk -F'\t' 'BEGIN{OFS="\t"} NR==2{$29 = ($29 == "NA" ? "1.0" : "NA")} {print}' \
    "${WORKDIR}/results.tsv" > "${WORKDIR}/tampered_na.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_na.tsv" > "${WORKDIR}/tampered_na.report" 2>&1
RC_NA=$?
set -e
head -n 2 "${WORKDIR}/tampered_na.report"
tail -n 2 "${WORKDIR}/tampered_na.report"
if [[ "${RC_NA}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on NA mismatch (got ${RC_NA})" >&2
    exit 1
fi

echo "[sato-a3-g0low-cpp] running compare wrong-header failure test..."
awk -F'\t' 'BEGIN{OFS="\t"} NR==1{$1="bucket"} {print}' \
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
echo "[sato-a3-g0low-cpp] all comparator checks verified"

# 7. Atomically publish results.tsv and vc-synthetic.tsv to /orangefs/training/claude/tribe-music/a3-g0low/cpp/
cp "${WORKDIR}/results.tsv" "${OUT_DIR}/results.tsv.tmp.${SLURM_JOB_ID}"
mv "${OUT_DIR}/results.tsv.tmp.${SLURM_JOB_ID}" "${OUT_DIR}/results.tsv"

cp "${WORKDIR}/vc-synthetic.tsv" "${OUT_DIR}/vc-synthetic.tsv.tmp.${SLURM_JOB_ID}"
mv "${OUT_DIR}/vc-synthetic.tsv.tmp.${SLURM_JOB_ID}" "${OUT_DIR}/vc-synthetic.tsv"

RESULTS_SHA256="$(sha256sum "${OUT_DIR}/results.tsv" | awk '{print $1}')"
VC_SHA256="$(sha256sum "${OUT_DIR}/vc-synthetic.tsv" | awk '{print $1}')"
echo "[sato-a3-g0low-cpp] published ${OUT_DIR}/results.tsv lines=${RESULTS_LINES} sha256=${RESULTS_SHA256}"
echo "[sato-a3-g0low-cpp] published ${OUT_DIR}/vc-synthetic.tsv lines=${VC_LINES} sha256=${VC_SHA256}"

echo "[sato-a3-g0low-cpp] === vc-synthetic.tsv ==="
cat "${OUT_DIR}/vc-synthetic.tsv"

echo "[sato-a3-g0low-cpp] === Cell Medians (G1..G5 and J1..J5) ==="
"${WORKDIR}/bin/compare" --medians "${OUT_DIR}/results.tsv"

echo "[sato-a3-g0low-cpp] DONE"
