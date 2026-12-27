#!/usr/bin/env bash
#SBATCH --job-name=sato-a3-q4-gen
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q4/cpp/slurm-gen-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/a3-q4/cpp/slurm-gen-%j.err
#
# ============================================================================
# [Sato] A3 Q4 — Lane C synthetic BASE tree generator job
# Pre-submission predictions (frozen BEFORE execution):
#
#   PG1 (Runtime / Wall Time):
#     Total Slurm job wall time in [3, 90] s (gen_q4 binary + CephFS sync +
#     SHA256SUMS verification) on 1 cpu-hpc node with 10 threads.
#
#   PG2 (Memory / MaxRSS):
#     Peak RSS in [0.2, 3.0] GiB (10 worker threads holding ~50 MiB GIfTI XML
#     + float32 buffers each, plus shared ~300 MiB prediction/evoked arrays).
#
#   PG3 (Generated synthetic tree invariants):
#     - Exact regular file count in synthetic/ before READY: 155 regular files
#       (4 .annot + 6 .f32 + 60 .func.gii + 60 .json + 30 confounds .tsv
#       ? -> 4 + 6 + 60 + 60 + 30 + EXPECTED.md = 161 regular files hashed in
#       SHA256SUMS), plus 6 symlinks, SHA256SUMS, and empty READY written last.
#     - Realized mean corr(x_T, e) across the 5 AUD parcels in [0.42, 0.58]
#       (target ~0.50), and across the 195 non-AUD parcels in [-0.08, +0.08].
#     - Every confounds TSV has 411 lines (1 header + 410 volume rows), 14
#       tab-separated columns, and exact string "n/a" in row 1 (first data row)
#       of the 6 *_derivative1 columns.
# ============================================================================

set -euo pipefail

Q4_ROOT="/orangefs/training/claude/tribe-music/a3-q4"
OUT_CPP_DIR="${Q4_ROOT}/cpp"
BIN_STAGE_DIR="${OUT_CPP_DIR}/bin"
GEN_MANIFEST="${BIN_STAGE_DIR}/GEN_COMMIT_MANIFEST.env"
Q1_SYNTH_ROOT="/orangefs/training/claude/tribe-music/a3-q1/synthetic"
SYNTH_OUT_ROOT="${Q4_ROOT}/synthetic"
REPO_URL="https://github.com/Sounio-lang/sounio.git"

if [[ ! -f "${GEN_MANIFEST}" ]]; then
    echo "ERROR: missing generator manifest ${GEN_MANIFEST}" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "${GEN_MANIFEST}"

TARGET_COMMIT="${SATO_Q4_GEN_COMMIT:-${MANIFEST_COMMIT}}"
if [[ "${TARGET_COMMIT}" != "${MANIFEST_COMMIT}" ]]; then
    echo "ERROR: commit mismatch (${TARGET_COMMIT} != ${MANIFEST_COMMIT})" >&2
    exit 1
fi

WORKDIR="/tmp/sato-a3-q4-gen-${SLURM_JOB_ID}"
trap 'rm -rf "${WORKDIR}"' EXIT
mkdir -p "${WORKDIR}/repo" "${WORKDIR}/bin" "${WORKDIR}/synthetic"

echo "[sato-a3-q4-gen] job_id=${SLURM_JOB_ID} host=$(hostname) date=$(date -Is)"
echo "[sato-a3-q4-gen] target_commit=${TARGET_COMMIT}"
echo "[sato-a3-q4-gen] workdir=${WORKDIR}"

# 1. Fetch exact commit from origin and check with git rev-parse and git cat-file
git -C "${WORKDIR}/repo" init -q
git -C "${WORKDIR}/repo" remote add origin "${REPO_URL}"
git -C "${WORKDIR}/repo" fetch --depth 1 origin "${TARGET_COMMIT}"
git -C "${WORKDIR}/repo" checkout -q --detach FETCH_HEAD

FETCHED_COMMIT="$(git -C "${WORKDIR}/repo" rev-parse HEAD)"
OBJ_TYPE="$(git -C "${WORKDIR}/repo" cat-file -t "${TARGET_COMMIT}")"
if [[ "${FETCHED_COMMIT}" != "${TARGET_COMMIT}" || "${OBJ_TYPE}" != "commit" ]]; then
    echo "ERROR: git commit verification failed (rev-parse=${FETCHED_COMMIT}, type=${OBJ_TYPE})" >&2
    exit 1
fi
git -C "${WORKDIR}/repo" cat-file -p "${TARGET_COMMIT}" | head -n 5

FETCHED_GEN_SHA="$(sha256sum "${WORKDIR}/repo/experiments/tribe_music_a3/gen_q4.cpp" | awk '{print $1}')"
FETCHED_EXP_SHA="$(sha256sum "${WORKDIR}/repo/experiments/tribe_music_a3/EXPECTED_SYNTHETIC.md" | awk '{print $1}')"
if [[ "${FETCHED_GEN_SHA}" != "${GEN_Q4_CPP_SHA256}" ]]; then
    echo "ERROR: gen_q4.cpp sha256 mismatch (${FETCHED_GEN_SHA} != ${GEN_Q4_CPP_SHA256})" >&2
    exit 1
fi
if [[ "${FETCHED_EXP_SHA}" != "${EXPECTED_MD_SHA256}" ]]; then
    echo "ERROR: EXPECTED_SYNTHETIC.md sha256 mismatch (${FETCHED_EXP_SHA} != ${EXPECTED_MD_SHA256})" >&2
    exit 1
fi

# 2. Materialize gen_q4 binary (compile on node if g++ + zlib.h present, else use sha256-verified static binary)
if command -v g++ >/dev/null 2>&1 && [[ -f /usr/include/zlib.h ]]; then
    echo "[sato-a3-q4-gen] compiling gen_q4.cpp on worker node: $(g++ --version | head -n1)"
    g++ -std=c++23 -O2 -ffp-contract=off -pthread -Wall -Wextra -Werror \
        "${WORKDIR}/repo/experiments/tribe_music_a3/gen_q4.cpp" -lz -o "${WORKDIR}/bin/gen_q4"
else
    echo "[sato-a3-q4-gen] using sha256-verified static binary (${COMPILER_INFO})"
    cp "${BIN_STAGE_DIR}/gen_q4-${TARGET_COMMIT}" "${WORKDIR}/bin/gen_q4"
    ACTUAL_BIN_SHA="$(sha256sum "${WORKDIR}/bin/gen_q4" | awk '{print $1}')"
    if [[ "${ACTUAL_BIN_SHA}" != "${GEN_Q4_BIN_SHA256}" ]]; then
        echo "ERROR: staged gen_q4 binary sha256 mismatch" >&2
        exit 1
    fi
    chmod +x "${WORKDIR}/bin/gen_q4"
fi

# 3. Run synthetic generation into local /tmp workdir first
T0_NS="$(date +%s%N)"
"${WORKDIR}/bin/gen_q4" "${Q1_SYNTH_ROOT}" "${WORKDIR}/synthetic"
T1_NS="$(date +%s%N)"
ELAPSED_MS=$(( (T1_NS - T0_NS) / 1000000 ))
echo "[sato-a3-q4-gen] gen_q4 runtime_ms=${ELAPSED_MS}"

# 4. Copy pre-registered EXPECTED.md, compute SHA256SUMS, and verify locally
cp "${WORKDIR}/repo/experiments/tribe_music_a3/EXPECTED_SYNTHETIC.md" "${WORKDIR}/synthetic/EXPECTED.md"
(
    cd "${WORKDIR}/synthetic"
    find . -type f ! -name 'SHA256SUMS' ! -name 'READY' | sed 's|^\./||' | LC_ALL=C sort \
        | xargs sha256sum > SHA256SUMS
    sha256sum -c --quiet SHA256SUMS
)
NUM_HASHED="$(wc -l < "${WORKDIR}/synthetic/SHA256SUMS")"
echo "[sato-a3-q4-gen] verified ${NUM_HASHED} files in local SHA256SUMS"
if [[ "${NUM_HASHED}" -ne 161 ]]; then
    echo "ERROR: expected 161 regular files in SHA256SUMS, got ${NUM_HASHED}" >&2
    exit 1
fi

# Verify confounds TSV row count and "n/a" in row 1 derivative columns
SAMPLE_TSV="${WORKDIR}/synthetic/derivatives/fmriprep-25.2.8/sub-001/func/sub-001_task-Test_run-01_desc-confounds_timeseries.tsv"
TSV_LINES="$(wc -l < "${SAMPLE_TSV}")"
NA_COUNT="$(head -n 2 "${SAMPLE_TSV}" | tail -n 1 | tr '\t' '\n' | grep -cx 'n/a')"
echo "[sato-a3-q4-gen] sample confounds TSV lines=${TSV_LINES} row0_na_cols=${NA_COUNT}"
if [[ "${TSV_LINES}" -ne 411 || "${NA_COUNT}" -ne 6 ]]; then
    echo "ERROR: confounds TSV validation failed (lines=${TSV_LINES}, na=${NA_COUNT})" >&2
    exit 1
fi

# 5. Publish to /orangefs/training/claude/tribe-music/a3-q4/synthetic/ (READY written STRICTLY LAST)
mkdir -p "${SYNTH_OUT_ROOT}"
find "${SYNTH_OUT_ROOT}" -mindepth 1 -delete
cp -a "${WORKDIR}/synthetic/." "${SYNTH_OUT_ROOT}/"
rm -f "${SYNTH_OUT_ROOT}/READY"
(
    cd "${SYNTH_OUT_ROOT}"
    sha256sum -c --quiet SHA256SUMS
)
echo "[sato-a3-q4-gen] CephFS SHA256SUMS verified; writing empty READY last"
: > "${SYNTH_OUT_ROOT}/READY"

SHA_SUMS_DIGEST="$(sha256sum "${SYNTH_OUT_ROOT}/SHA256SUMS" | awk '{print $1}')"
EXP_DIGEST="$(sha256sum "${SYNTH_OUT_ROOT}/EXPECTED.md" | awk '{print $1}')"
echo "[sato-a3-q4-gen] PUBLISHED ${SYNTH_OUT_ROOT}/READY"
echo "[sato-a3-q4-gen] EXPECTED.md sha256=${EXP_DIGEST}"
echo "[sato-a3-q4-gen] SHA256SUMS sha256=${SHA_SUMS_DIGEST}"
echo "[sato-a3-q4-gen] DONE"
