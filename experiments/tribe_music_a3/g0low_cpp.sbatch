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
# Contract: CONTRACT.md (sha256 e9bac3c87d0d6e1bf3ad846e31e6df28f166aeffc9abefc7e85adad50ac472a0)
# Amendment: AMENDMENT-1.md (sha256 7fd13dcfd54bf100b99782e7d3990bb249d9d8e7cff49937bf88adf4232483ef)
#
# Pre-submission predictions (calibrated from jobs 43446 on r770 and 43473 on dl380,
# frozen BEFORE submitting the post-amendment full run):
#
#   Calibration basis:
#     - Job 43446 (r770, 2 reps/cell, 16t): sim2_16t = 7.962 s, MaxRSS = 3.217 GiB
#     - Job 43473 (dl380, 200 reps/cell, 16t): full_sim_16t = 1,007.812 s,
#       vc_16t = 7.835 s, vc_1t = 30.247 s, Elapsed = 1,114 s, MaxRSS = 3.220 GiB
#
#   P1 (Full-Run Wall Time):
#     - 16-thread 24x200 (4,800-row, 37-column) simulation in [320, 1300] s.
#     - Total Slurm job wall time (full sim + 1-rep 1t determinism + vc 16t/1t +
#       pre-amendment 33-col identity check + comparator test suite) in [360, 1500] s.
#
#   P2 (Full-Run Memory / MaxRSS):
#     - Peak Slurm job MaxRSS in [2.5, 4.5] GiB (point estimate ~3.22 GiB).
#
#   P3 (Output Schema, Sorting & Worker-Count Independence):
#     - cpp/results.tsv has 4,801 lines (header + 4,800 rows) and 37 tab-separated
#       columns strictly sorted by (cell, rep).
#     - rep=0 slice (24 rows, 37 columns) of 16-thread full run is byte-identical
#       to 1-thread run.
#     - cpp/vc-synthetic.tsv has 25 lines (header + 24 rows, adding K.1..K.4) with
#       16-thread and 1-thread executions producing identical SHA-256, and its
#       first 21 lines match pre-amendment vc-synthetic.tsv SHA-256
#       (9804759104ad3829a3b7dbc52b306333c1d8a97e9a67c545bed34b9ba6897960).
#
#   P4 (Pre-Amendment 33-Column Identity):
#     - cut -f1-33 results.tsv is byte-for-byte identical to results-pre-amendment.tsv
#       (sha256: 2eccec44d0318c0e4b4817761485157bf2ceaa518ce7407557326815eb0359f3)
#       across all 4,801 lines.
#
#   P5 (Comparator Contract — BRIEF-C + AMENDMENT-1):
#     - compare exits 0 on 4,800 vs 4,800, 4,800 vs 480 (rep 0..19) in both orders,
#       and vc 24 vs 24; exits 1 on tampered value (+1e-6), missing row in 0..19,
#       extra row (0, 20) on a 20-rep slice, missing row in 0..199, NA mismatch,
#       and wrong header.
# ============================================================================

set -euo pipefail

G0LOW_ROOT="/orangefs/training/claude/tribe-music/a3-g0low"
Q4_SYNTH="/orangefs/training/claude/tribe-music/a3-q4/synthetic"
OUT_DIR="${G0LOW_ROOT}/cpp"
BIN_STAGE_DIR="${OUT_DIR}/bin"
MANIFEST_ENV="${BIN_STAGE_DIR}/COMMIT_MANIFEST.env"
PRE_AMEND_TSV="${OUT_DIR}/results-pre-amendment.tsv"
PRE_AMEND_SHA="2eccec44d0318c0e4b4817761485157bf2ceaa518ce7407557326815eb0359f3"
PRE_AMEND_VC_SHA="9804759104ad3829a3b7dbc52b306333c1d8a97e9a67c545bed34b9ba6897960"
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
if [[ ! -f "${PRE_AMEND_TSV}" ]]; then
    echo "ERROR: missing pre-amendment baseline ${PRE_AMEND_TSV}" >&2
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

# Cross-check vc build if node g++ and zlib.h are present
if command -v g++ >/dev/null 2>&1 && [[ -f /usr/include/zlib.h ]]; then
    echo "[sato-a3-g0low-cpp] node g++ available ($(g++ --version | head -n1)); compiling cross-check binary"
    g++ -std=c++23 -O2 -ffp-contract=off -pthread -Wall -Wextra -Werror \
        "${WORKDIR}/repo/experiments/tribe_music_a3/g0low.cpp" -lz -o "${WORKDIR}/bin/g0low_node"
    SATO_G0LOW_THREADS=16 "${WORKDIR}/bin/g0low_node" vc "${VC_INPUT}" "${WORKDIR}/vc_node.tsv" > "${WORKDIR}/vc_node.log"
fi

# 3. Full 24 x 200 = 4,800 replicate simulation with 16 threads (37 columns)
T0_NS="$(date +%s%N)"
SATO_G0LOW_THREADS=16 "${WORKDIR}/bin/g0low" "${WORKDIR}/results.tsv" 200
T1_NS="$(date +%s%N)"
FULL_SIM_16T_MS=$(( (T1_NS - T0_NS) / 1000000 ))
RESULTS_LINES="$(wc -l < "${WORKDIR}/results.tsv")"
RESULTS_COLS="$(awk -F'\t' 'NR==1{print NF}' "${WORKDIR}/results.tsv")"
echo "[sato-a3-g0low-cpp] full_sim_16t_ms=${FULL_SIM_16T_MS} lines=${RESULTS_LINES} cols=${RESULTS_COLS}"
if [[ "${RESULTS_LINES}" -ne 4801 || "${RESULTS_COLS}" -ne 37 ]]; then
    echo "ERROR: unexpected results.tsv dimensions (lines=${RESULTS_LINES}, cols=${RESULTS_COLS})" >&2
    exit 1
fi

# Verify strict (cell, rep) sort order and column count on every line
awk -F'\t' '
    NR == 1 { if (NF != 37) { print "BAD_HDR_NF=" NF; exit 1 }; next }
    {
        if (NF != 37) { print "BAD_NF line=" NR " nf=" NF; exit 1 }
        c = $1 + 0; r = $2 + 0
        if (NR > 2 && !(c > pc || (c == pc && r > pr))) {
            print "UNSORTED line=" NR " (" pc "," pr ")->(" c "," r ")"
            exit 1
        }
        pc = c; pr = r
    }
' "${WORKDIR}/results.tsv"
echo "[sato-a3-g0low-cpp] sort_and_width_check=PASS"

# 4. Pre-amendment 33-column identity check
ACTUAL_PRE33_SHA="$(cut -f1-33 "${WORKDIR}/results.tsv" | sha256sum | awk '{print $1}')"
BASE_PRE33_SHA="$(sha256sum "${PRE_AMEND_TSV}" | awk '{print $1}')"
echo "[sato-a3-g0low-cpp] pre_amend_33col_sha=${ACTUAL_PRE33_SHA} baseline_sha=${BASE_PRE33_SHA}"
if [[ "${ACTUAL_PRE33_SHA}" != "${PRE_AMEND_SHA}" || "${BASE_PRE33_SHA}" != "${PRE_AMEND_SHA}" ]]; then
    echo "ERROR: first 33 columns differ from results-pre-amendment.tsv" >&2
    exit 1
fi

# Report NA counts only (no scientific values)
awk -F'\t' 'NR>1{ for(i=29;i<=33;i++) if($i=="NA") jna++; for(i=34;i<=37;i++) if($i=="NA") kna++ } END{ print "[sato-a3-g0low-cpp] na_cells_J1_J5=" jna+0 " na_cells_K1_K4=" kna+0 }' "${WORKDIR}/results.tsv"

# 5. Worker-count independence check: 1-thread run on rep=0 (24 cells, 37 columns) vs 16-thread slice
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

# 6. Variance mode (vc) on ../a3-q4/synthetic/ with 16 threads and 1 thread (25 lines = header + 24 rows)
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
VC_FIRST21_SHA="$(head -n 21 "${WORKDIR}/vc-synthetic.tsv" | sha256sum | awk '{print $1}')"
echo "[sato-a3-g0low-cpp] vc_16t_ms=${VC_16T_MS} vc_1t_ms=${VC_1T_MS} lines=${VC_LINES} sha_16t=${SHA_VC_16T} sha_1t=${SHA_VC_1T} first21_sha=${VC_FIRST21_SHA}"
if [[ "${SHA_VC_16T}" != "${SHA_VC_1T}" || "${VC_LINES}" -ne 25 || "${VC_FIRST21_SHA}" != "${PRE_AMEND_VC_SHA}" ]]; then
    echo "ERROR: vc mode determinism, line count (25), or first-21-line identity check failed" >&2
    exit 1
fi
if [[ -f "${WORKDIR}/vc_node.tsv" ]]; then
    "${WORKDIR}/bin/compare" "${WORKDIR}/vc-synthetic.tsv" "${WORKDIR}/vc_node.tsv"
fi

# 7. Comparator verification (4800 vs 4800, 4800 vs 480 both ways, vc 24 vs 24, and all failure cases)
echo "[sato-a3-g0low-cpp] running compare positive checks..."
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/results.tsv" | tail -n 1
awk -F'\t' 'NR==1 || ($2 + 0) < 20' "${WORKDIR}/results.tsv" > "${WORKDIR}/short_480.tsv"
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/short_480.tsv" | tail -n 1
"${WORKDIR}/bin/compare" "${WORKDIR}/short_480.tsv" "${WORKDIR}/results.tsv" | tail -n 1
"${WORKDIR}/bin/compare" "${WORKDIR}/vc-synthetic.tsv" "${WORKDIR}/vc-synthetic.tsv" | tail -n 1

echo "[sato-a3-g0low-cpp] running compare negative checks..."
awk -F'\t' 'BEGIN{OFS="\t"} NR==2{$37 = $37 + 0.000001} {print}' \
    "${WORKDIR}/short_480.tsv" > "${WORKDIR}/tampered_val.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_val.tsv" > "${WORKDIR}/tampered_val.report" 2>&1
RC_VAL=$?
set -e
tail -n 1 "${WORKDIR}/tampered_val.report"
if [[ "${RC_VAL}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on tampered value (got ${RC_VAL})" >&2
    exit 1
fi

awk -F'\t' '!($1 == "3" && $2 == "12")' "${WORKDIR}/short_480.tsv" > "${WORKDIR}/missing_short.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/missing_short.tsv" > "${WORKDIR}/missing_short.report" 2>&1
RC_MISS_SHORT=$?
set -e
tail -n 1 "${WORKDIR}/missing_short.report"
if [[ "${RC_MISS_SHORT}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on missing row in 0..19 (got ${RC_MISS_SHORT})" >&2
    exit 1
fi

{ cat "${WORKDIR}/short_480.tsv"; awk -F'\t' '$1 == "0" && $2 == "20"' "${WORKDIR}/results.tsv"; } > "${WORKDIR}/extra_short.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/extra_short.tsv" > "${WORKDIR}/extra_short.report" 2>&1
RC_EXTRA_SHORT=$?
set -e
tail -n 1 "${WORKDIR}/extra_short.report"
if [[ "${RC_EXTRA_SHORT}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on extra row (0,20) in 20-rep slice (got ${RC_EXTRA_SHORT})" >&2
    exit 1
fi

awk 'NR != 42' "${WORKDIR}/results.tsv" > "${WORKDIR}/missing_full.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/missing_full.tsv" > "${WORKDIR}/missing_full.report" 2>&1
RC_MISS_FULL=$?
set -e
tail -n 1 "${WORKDIR}/missing_full.report"
if [[ "${RC_MISS_FULL}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on missing row in 0..199 (got ${RC_MISS_FULL})" >&2
    exit 1
fi

awk -F'\t' 'BEGIN{OFS="\t"} NR==2{$29 = ($29 == "NA" ? "1.0" : "NA")} {print}' \
    "${WORKDIR}/short_480.tsv" > "${WORKDIR}/tampered_na.tsv"
set +e
"${WORKDIR}/bin/compare" "${WORKDIR}/results.tsv" "${WORKDIR}/tampered_na.tsv" > "${WORKDIR}/tampered_na.report" 2>&1
RC_NA=$?
set -e
tail -n 1 "${WORKDIR}/tampered_na.report"
if [[ "${RC_NA}" -ne 1 ]]; then
    echo "ERROR: compare did not exit 1 on NA mismatch (got ${RC_NA})" >&2
    exit 1
fi

awk -F'\t' 'BEGIN{OFS="\t"} NR==1{$1="bucket"} {print}' \
    "${WORKDIR}/short_480.tsv" > "${WORKDIR}/tampered_hdr.tsv"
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

# 8. Atomically publish results.tsv and vc-synthetic.tsv to /orangefs/training/claude/tribe-music/a3-g0low/cpp/
cp "${WORKDIR}/results.tsv" "${OUT_DIR}/results.tsv.tmp.${SLURM_JOB_ID}"
mv "${OUT_DIR}/results.tsv.tmp.${SLURM_JOB_ID}" "${OUT_DIR}/results.tsv"

cp "${WORKDIR}/vc-synthetic.tsv" "${OUT_DIR}/vc-synthetic.tsv.tmp.${SLURM_JOB_ID}"
mv "${OUT_DIR}/vc-synthetic.tsv.tmp.${SLURM_JOB_ID}" "${OUT_DIR}/vc-synthetic.tsv"

RESULTS_SHA256="$(sha256sum "${OUT_DIR}/results.tsv" | awk '{print $1}')"
VC_SHA256="$(sha256sum "${OUT_DIR}/vc-synthetic.tsv" | awk '{print $1}')"
echo "[sato-a3-g0low-cpp] published ${OUT_DIR}/results.tsv lines=${RESULTS_LINES} cols=${RESULTS_COLS} sha256=${RESULTS_SHA256}"
echo "[sato-a3-g0low-cpp] published ${OUT_DIR}/vc-synthetic.tsv lines=${VC_LINES} sha256=${VC_SHA256}"
echo "[sato-a3-g0low-cpp] DONE"
