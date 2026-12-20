#!/usr/bin/env bash
# [Sato] A3 Q1 — Lane A, Item 2: C++23 GTZAN stimulus builder and loudness extractor.
# Source branch: research/sato-a3-q1
# Pinned source commit: f8cd0d502a537ebeb9e0951b79b34e9beee8c896
# No Python is used anywhere in this job.
#
# Pre-stated predictions:
#   A2-P1: All 5 subjects have identical test events.tsv across runs 1..6; 60 distinct test clips;
#          row 0 equals row 40 bit-for-bit in all 18 generated WAVs.
#   A2-P2: All 18 16-bit mono 22,050 Hz WAVs under BASE/restricted/a3-q1-stim/ (mode 0700) have
#          exact length 41 * 330,750 = 13,560,750 samples (27,121,544 bytes; 615.000000 s), every
#          clip RMS is within 1e-3 of 0.1, and loud/run-0R.txt has 615 finite lines per run.
#   A2-P3: Wall time < 5 minutes on cpu-hpc; peak RSS < 8 GiB; zero audio written outside
#          BASE/restricted/a3-q1-stim/.

#SBATCH --job-name=a3-q1-laneA-stim
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q1/receipts/laneA/slurm-%x-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/a3-q1/receipts/laneA/slurm-%x-%j.err

set -euo pipefail

BASE=/orangefs/training/claude/tribe-music
STIM_DIR="$BASE/restricted/a3-q1-stim"
LOUD_DIR="$BASE/a3-q1/loud"
RECEIPT_DIR="$BASE/a3-q1/receipts/laneA"
SCRATCH="/tmp/a3-q1-laneA-stim-${SLURM_JOB_ID}"
REPO="$SCRATCH/repo"
EXPECTED_COMMIT=f8cd0d502a537ebeb9e0951b79b34e9beee8c896

cleanup() {
  rm -rf "$SCRATCH"
}
trap cleanup EXIT

mkdir -p "$RECEIPT_DIR" "$SCRATCH/home" "$SCRATCH/xdg-cache" "$LOUD_DIR"
install -d -m 0700 "$STIM_DIR"
export HOME="$SCRATCH/home"
export XDG_CACHE_HOME="$SCRATCH/xdg-cache"

STARTED_ISO="$(date --iso-8601=seconds)"
SECONDS=0

git init -q "$REPO"
git -C "$REPO" remote add origin https://github.com/Sounio-lang/sounio.git
git -C "$REPO" fetch --depth=1 origin "$EXPECTED_COMMIT"
git -C "$REPO" checkout -q --detach FETCH_HEAD
test "$(git -C "$REPO" rev-parse HEAD)" = "$EXPECTED_COMMIT"

if command -v g++ >/dev/null 2>&1; then
  CXX_CMD=(g++)
elif command -v clang++ >/dev/null 2>&1; then
  CXX_CMD=(clang++)
elif [[ -x /orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig ]]; then
  export ZIG_GLOBAL_CACHE_DIR="$SCRATCH/zig-cache"
  export ZIG_LOCAL_CACHE_DIR="$SCRATCH/zig-local-cache"
  CXX_CMD=(/orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig c++)
else
  echo "ERROR: no C++23 compiler found on worker" >&2
  exit 2
fi

CXX_VER="$("${CXX_CMD[@]}" --version | head -n1)"
"${CXX_CMD[@]}" -std=c++23 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
  "$REPO/experiments/tribe_music_a3/laneA/stim_gen.cpp" \
  -o "$SCRATCH/stim_gen"

"$SCRATCH/stim_gen" --base "$BASE"

# Strict post-run checks
chmod 0700 "$STIM_DIR"
test "$(stat -c '%a' "$STIM_DIR")" = "700"
N_WAV="$(find "$STIM_DIR" -maxdepth 1 -type f -name '*.wav' -size 27121544c | wc -l)"
test "$N_WAV" -eq 18
N_TMP_WAV="$(find "$SCRATCH" -type f -name '*.wav' | wc -l)"
test "$N_TMP_WAV" -eq 0

for r in 1 2 3 4 5 6; do
  lf="$LOUD_DIR/run-0${r}.txt"
  test "$(wc -l < "$lf")" -eq 615
done

(
  cd "$STIM_DIR"
  umask 0077
  sha256sum true-run-0*.wav wrongtrack-run-0*.wav indexplus1-run-0*.wav > SHA256SUMS
  chmod 0600 SHA256SUMS
  sha256sum -c SHA256SUMS > /dev/null
)

(
  cd "$LOUD_DIR"
  sha256sum run-01.txt run-02.txt run-03.txt run-04.txt run-05.txt run-06.txt > SHA256SUMS
  sha256sum -c SHA256SUMS > /dev/null
)

ELAPSED_SEC="$SECONDS"
FINISHED_ISO="$(date --iso-8601=seconds)"
STIM_SUMS_SHA="$(sha256sum "$STIM_DIR/SHA256SUMS" | cut -d' ' -f1)"
LOUD_SUMS_SHA="$(sha256sum "$LOUD_DIR/SHA256SUMS" | cut -d' ' -f1)"

{
  echo "status=ESTABLISHED"
  echo "job_id=${SLURM_JOB_ID}"
  echo "job_name=${SLURM_JOB_NAME:-a3-q1-laneA-stim}"
  echo "node=${SLURMD_NODENAME:-unknown}"
  echo "partition=${SLURM_JOB_PARTITION:-unknown}"
  echo "qos=${SLURM_JOB_QOS:-unknown}"
  echo "source_commit=${EXPECTED_COMMIT}"
  echo "cxx_version=${CXX_VER}"
  echo "started=${STARTED_ISO}"
  echo "finished=${FINISHED_ISO}"
  echo "elapsed_seconds=${ELAPSED_SEC}"
  echo "stim_dir_mode=$(stat -c '%a' "$STIM_DIR")"
  echo "n_wav_files=${N_WAV}"
  echo "stim_sha256sums_sha256=${STIM_SUMS_SHA}"
  echo "loud_sha256sums_sha256=${LOUD_SUMS_SHA}"
} | tee "$RECEIPT_DIR/stimuli-job-${SLURM_JOB_ID}.txt"
