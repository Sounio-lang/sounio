#!/usr/bin/env bash
#SBATCH --job-name=sato-a3-q5-cpp-real
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q5/cpp/slurm-real-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/a3-q5/cpp/slurm-real-%j.err
#
# ============================================================================
# [Sato] A3 Q5 — Lane C (C++23) Slurm job for the ONE real-data run
# NOTE (CONTRACT.md §9): Prepared by Lane C; takes <BASE> as argument ($1)
# and MUST NOT be submitted by Lane C (coordinator alone runs real data, once).
# Usage: sbatch q5_real.sbatch <BASE> [out.tsv]
#
# Pre-submission predictions for real data (5 subjects x 6 runs):
#   - Wall time: [8, 120] s on 12 CPUs of cpu-hpc.
#   - MaxRSS: [1.0, 5.5] GiB (well within 24G allocation).
#   - Output schema: 2,616 lines (header + 2,615 rows), passing q5_compare
#     schema check and internal Q4 AUD equivalence check with zero refused files.
# ============================================================================

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: sbatch $0 <BASE> [out.tsv]" >&2
    exit 1
fi

BASE="${1%/}"
Q5_DIR="${BASE}/a3-q5"
CPP_DIR="${Q5_DIR}/cpp"
BIN_DIR="${CPP_DIR}/bin"
MANIFEST_ENV="${BIN_DIR}/COMMIT_MANIFEST.env"
OUT_TSV="${2:-${Q5_DIR}/real/cpp.tsv}"

if [[ -e "${OUT_TSV}" ]]; then
    echo "ERROR: output ${OUT_TSV} already exists; refusing to overwrite real-data result" >&2
    exit 1
fi

echo "696eba8bc5b111068e1358915a5043367c96de0a5670c92489cc29fb7500b1a2  ${Q5_DIR}/CONTRACT.md" | sha256sum -c -

if [[ ! -f "${MANIFEST_ENV}" ]]; then
    echo "ERROR: missing manifest ${MANIFEST_ENV}" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "${MANIFEST_ENV}"

W="/tmp/sato-a3-q5-cpp-real-${SLURM_JOB_ID}"
trap 'rm -rf "${W}"' EXIT
mkdir -p "${W}/repo" "${W}/bin"

echo "[sato-a3-q5-cpp-real] job_id=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is)"
echo "[sato-a3-q5-cpp-real] BASE=${BASE} OUT_TSV=${OUT_TSV} commit=${MANIFEST_COMMIT}"

# Verify exact commit from origin via git rev-parse and git cat-file
git -C "${W}/repo" init -q
git -C "${W}/repo" remote add origin "https://github.com/Sounio-lang/sounio.git"
git -C "${W}/repo" fetch --depth 1 origin "${MANIFEST_COMMIT}"
git -C "${W}/repo" checkout -q --detach FETCH_HEAD
test "$(git -C "${W}/repo" rev-parse HEAD)" = "${MANIFEST_COMMIT}"
test "$(git -C "${W}/repo" cat-file -t "${MANIFEST_COMMIT}")" = "commit"
test "$(sha256sum "${W}/repo/experiments/tribe_music_a3/q5.cpp" | awk '{print $1}')" = "${Q5_CPP_SHA256}"
test "$(sha256sum "${W}/repo/experiments/tribe_music_a3/q5_compare.cpp" | awk '{print $1}')" = "${Q5_COMPARE_CPP_SHA256}"

# Verify staged static binaries
cp "${BIN_DIR}/q5-${MANIFEST_COMMIT}" "${W}/bin/q5"
cp "${BIN_DIR}/q5_compare-${MANIFEST_COMMIT}" "${W}/bin/q5_compare"
chmod +x "${W}/bin/q5" "${W}/bin/q5_compare"
test "$(sha256sum "${W}/bin/q5" | awk '{print $1}')" = "${Q5_BIN_SHA256}"
test "$(sha256sum "${W}/bin/q5_compare" | awk '{print $1}')" = "${Q5_COMPARE_BIN_SHA256}"

# Gate: synthetic Q5 table must pass 2,615-key schema & Q4 overlap before touching real data
"${W}/bin/q5_compare" "${CPP_DIR}/results.tsv" "${CPP_DIR}/results.tsv" > "${W}/synth_self.txt"
"${W}/bin/q5_compare" --q4 "${CPP_DIR}/results.tsv" "${BASE}/a3-q4/cpp/results.tsv" > "${W}/synth_q4.txt"

# Run Q5 C++23 analysis on BASE
SATO_Q5_THREADS=12 "${W}/bin/q5" "${BASE}" "${W}/cpp.tsv"
"${W}/bin/q5_compare" "${W}/cpp.tsv" "${W}/cpp.tsv" > "${W}/real_schema_check.txt"
tail -n 1 "${W}/real_schema_check.txt"

mkdir -p "$(dirname "${OUT_TSV}")"
cp "${W}/cpp.tsv" "${OUT_TSV}.tmp.${SLURM_JOB_ID}"
mv "${OUT_TSV}.tmp.${SLURM_JOB_ID}" "${OUT_TSV}"

wc -l "${OUT_TSV}"
sha256sum "${OUT_TSV}"
echo "[sato-a3-q5-cpp-real] end=$(date -Is)"
