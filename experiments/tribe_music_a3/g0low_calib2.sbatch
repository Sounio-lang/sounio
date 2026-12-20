#!/usr/bin/env bash
#SBATCH --job-name=sato-a3-g0low-c2
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-g0low/cpp/slurm-calib2-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/a3-g0low/cpp/slurm-calib2-%j.err
#
# ============================================================================
# [Sato] A3: low-signal gate — Lane C (C++23) 2-replicate pre-run calibration
# Contract §7: "Before the full run: 2 replicates per cell, and write in the
# job header the predicted time and memory of the full run."
#
# Pre-submission predictions for this 2-replicate calibration job (48 rows):
#   PC1 (Wall Time, 8-way register-blocked compute_fc_19900):
#     16-thread 2-rep simulation in [2.0, 12.0] s; 1-thread 2-rep determinism
#     check in [25.0, 160.0] s; vc mode on a3-q4/synthetic (16t + 1t) in
#     [4.0, 50.0] s; total job wall time in [35, 240] s.
#   PC2 (Memory / MaxRSS):
#     Peak job MaxRSS in [1.0, 4.5] GiB (sim mode ~0.9 GiB across 16 workers;
#     vc mode 6 GIfTI clean/align workers ~3.2 GiB).
#   PC3 (Worker-count & bit-exactness invariance):
#     16-thread and 1-thread outputs are byte-identical (identical SHA-256 =
#     39f139b8e97e7810232681aca9549061b3cd1d27f6317a497ff0e0b80acfdc8f from
#     unjammed job 43394) for 2-rep simulation (49 lines, 33 cols) and vc mode
#     (21 lines, SHA-256 = 9804759104ad3829a3b7dbc52b306333c1d8a97e9a67c545bed34b9ba6897960).
#   PC4 (Comparator checks):
#     compare exits 0 on identical TSVs and exits 1 on tampered value (+1e-6),
#     missing row, NA mismatch, and wrong header for both sim and vc schemas.
# ============================================================================

set -euo pipefail

G0LOW_ROOT="/orangefs/training/claude/tribe-music/a3-g0low"
Q4_SYNTH="/orangefs/training/claude/tribe-music/a3-q4/synthetic"
OUT_DIR="${G0LOW_ROOT}/cpp"
BIN_STAGE_DIR="${OUT_DIR}/bin"
MANIFEST_ENV="${BIN_STAGE_DIR}/COMMIT_MANIFEST.env"
REPO_URL="https://github.com/Sounio-lang/sounio.git"

# Guard against touching real data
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

WORKDIR="/tmp/sato-a3-g0low-c2-${SLURM_JOB_ID}"
trap 'rm -rf "${WORKDIR}"' EXIT
mkdir -p "${WORKDIR}/repo" "${WORKDIR}/bin"

echo "[g0low-calib2] job_id=${SLURM_JOB_ID} host=$(hostname) date=$(date -Is)"
echo "[g0low-calib2] target_commit=${TARGET_COMMIT}"
echo "[g0low-calib2] vc_input=${VC_INPUT}"
echo "[g0low-calib2] workdir=${WORKDIR}"

# 1. Fetch exact commit and verify with git rev-parse and git cat-file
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

# 2. Copy and SHA-256 verify the staged static binaries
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

# 3. Run 2 replicates per cell (48 rows) with 16 threads and 1 thread
T0_NS="$(date +%s%N)"
SATO_G0LOW_THREADS=16 "${WORKDIR}/bin/g0low" "${WORKDIR}/sim2_16t.tsv" 2
T1_NS="$(date +%s%N)"
SIM2_16T_MS=$(( (T1_NS - T0_NS) / 1000000 ))

T2_NS="$(date +%s%N)"
SATO_G0LOW_THREADS=1 "${WORKDIR}/bin/g0low" "${WORKDIR}/sim2_1t.tsv" 2
T3_NS="$(date +%s%N)"
SIM2_1T_MS=$(( (T3_NS - T2_NS) / 1000000 ))

SHA_SIM2_16T="$(sha256sum "${WORKDIR}/sim2_16t.tsv" | awk '{print $1}')"
SHA_SIM2_1T="$(sha256sum "${WORKDIR}/sim2_1t.tsv" | awk '{print $1}')"
LINES_SIM2="$(wc -l < "${WORKDIR}/sim2_16t.tsv")"
COLS_SIM2="$(awk -F'\t' 'NR==1{print NF}' "${WORKDIR}/sim2_16t.tsv")"
echo "[g0low-calib2] sim2_16t_ms=${SIM2_16T_MS} sim2_1t_ms=${SIM2_1T_MS} lines=${LINES_SIM2} cols=${COLS_SIM2}"
echo "[g0low-calib2] sha_16t=${SHA_SIM2_16T} sha_1t=${SHA_SIM2_1T}"

if [[ "${SHA_SIM2_16T}" != "${SHA_SIM2_1T}" ]]; then
    echo "ERROR: worker-count dependence in sim mode" >&2
    exit 1
fi
if [[ "${LINES_SIM2}" -ne 49 || "${COLS_SIM2}" -ne 33 ]]; then
    echo "ERROR: unexpected sim2 dimensions (lines=${LINES_SIM2}, cols=${COLS_SIM2})" >&2
    exit 1
fi

# 4. Run vc mode on a3-q4/synthetic with 16 threads and 1 thread
T4_NS="$(date +%s%N)"
SATO_G0LOW_THREADS=16 "${WORKDIR}/bin/g0low" vc "${VC_INPUT}" "${WORKDIR}/vc_16t.tsv"
T5_NS="$(date +%s%N)"
VC_16T_MS=$(( (T5_NS - T4_NS) / 1000000 ))

T6_NS="$(date +%s%N)"
SATO_G0LOW_THREADS=1 "${WORKDIR}/bin/g0low" vc "${VC_INPUT}" "${WORKDIR}/vc_1t.tsv" > "${WORKDIR}/vc_1t.log"
T7_NS="$(date +%s%N)"
VC_1T_MS=$(( (T7_NS - T6_NS) / 1000000 ))

SHA_VC_16T="$(sha256sum "${WORKDIR}/vc_16t.tsv" | awk '{print $1}')"
SHA_VC_1T="$(sha256sum "${WORKDIR}/vc_1t.tsv" | awk '{print $1}')"
LINES_VC="$(wc -l < "${WORKDIR}/vc_16t.tsv")"
echo "[g0low-calib2] vc_16t_ms=${VC_16T_MS} vc_1t_ms=${VC_1T_MS} lines=${LINES_VC}"
echo "[g0low-calib2] vc_sha_16t=${SHA_VC_16T} vc_sha_1t=${SHA_VC_1T}"
cat "${WORKDIR}/vc_16t.tsv"

if [[ "${SHA_VC_16T}" != "${SHA_VC_1T}" || "${LINES_VC}" -ne 21 ]]; then
    echo "ERROR: vc mode determinism or row count check failed" >&2
    exit 1
fi

# 5. Verify comparator on sim2 and vc TSVs (identical, tampered value, missing row)
"${WORKDIR}/bin/compare" "${WORKDIR}/sim2_16t.tsv" "${WORKDIR}/sim2_1t.tsv"
"${WORKDIR}/bin/compare" "${WORKDIR}/vc_16t.tsv" "${WORKDIR}/vc_1t.tsv"

awk -F'\t' 'BEGIN{OFS="\t"} NR==2{$3 = $3 + 0.000001} {print}' \
    "${WORKDIR}/sim2_16t.tsv" > "${WORKDIR}/sim2_tampered.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/sim2_16t.tsv" "${WORKDIR}/sim2_tampered.tsv" > "${WORKDIR}/tamp.log" 2>&1
RC_TAMP=$?
awk 'NR != 10' "${WORKDIR}/sim2_16t.tsv" > "${WORKDIR}/sim2_missing.tsv"
"${WORKDIR}/bin/compare" "${WORKDIR}/sim2_16t.tsv" "${WORKDIR}/sim2_missing.tsv" > "${WORKDIR}/miss.log" 2>&1
RC_MISS=$?
set -e
if [[ "${RC_TAMP}" -ne 1 || "${RC_MISS}" -ne 1 ]]; then
    echo "ERROR: compare failed negative tests (rc_tamp=${RC_TAMP}, rc_miss=${RC_MISS})" >&2
    exit 1
fi

echo "[g0low-calib2] CALIBRATION_2REP_DONE sim2_16t_ms=${SIM2_16T_MS} est_full_200rep_16t_ms=$(( SIM2_16T_MS * 100 ))"
