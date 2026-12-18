#!/usr/bin/env bash
# [Sato] A3 Q1 — Lane A, Item 4: C++23 deterministic synthetic verification case.
# Source branch: research/sato-a3-q1
# Pinned source commit: c234292a9d30fb50cd55ba7e2b917d1c11ff244b
#
# Pre-stated predictions:
#   A4-P1: 5 subjects x 6 runs x 2 hemispheres = 60 .func.gii (410 float32 GZipBase64Binary arrays,
#          Dim0=10242) + 60 .json sidecars (TR=1.5, StartTime=0.709), 18 .f32 prediction files
#          (50,390,640 bytes each), 6 loud/run-0R.txt (615 lines each), all values finite.
#   A4-P2: EXPECTED.md written with analytical derivation of E[r], E[r_spec], E[nc] in AUD, and
#          global lag peak strictly at L = 0 both analytically and for all 5 subjects.
#   A4-P3: Wall time < 10 minutes on cpu-hpc; peak RSS < 16 GiB.

#SBATCH --job-name=a3-q1-laneA-synth
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q1/receipts/laneA/slurm-%x-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/a3-q1/receipts/laneA/slurm-%x-%j.err

set -euo pipefail

BASE=/orangefs/training/claude/tribe-music
OUT_SYNTH="$BASE/a3-q1/synthetic"
RECEIPT_DIR="$BASE/a3-q1/receipts/laneA"
SCRATCH="/tmp/a3-q1-laneA-synth-${SLURM_JOB_ID}"
REPO="$SCRATCH/repo"
EXPECTED_COMMIT=c234292a9d30fb50cd55ba7e2b917d1c11ff244b

cleanup() {
  rm -rf "$SCRATCH"
}
trap cleanup EXIT

mkdir -p "$RECEIPT_DIR" "$SCRATCH/home" "$SCRATCH/xdg-cache" "$OUT_SYNTH"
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
"${CXX_CMD[@]}" -std=c++23 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -pthread \
  "$REPO/experiments/tribe_music_a3/laneA/synth_gen.cpp" \
  -o "$SCRATCH/synth_gen"

"$SCRATCH/synth_gen" \
  --base "$BASE" \
  --out "$OUT_SYNTH" \
  --threads "${SLURM_CPUS_PER_TASK:-16}"

# Verify deliverables strictly before stamping SHA256SUMS
N_GII="$(find "$OUT_SYNTH/derivatives/fmriprep-25.2.8" -type f -name '*.func.gii' | wc -l)"
N_JSON="$(find "$OUT_SYNTH/derivatives/fmriprep-25.2.8" -type f -name '*.json' | wc -l)"
N_F32="$(find "$OUT_SYNTH/a3-q1/preds" -type f -name '*.f32' -size 50390640c | wc -l)"
N_LOUD="$(find "$OUT_SYNTH/a3-q1/loud" -type f -name 'run-0*.txt' | wc -l)"
test "$N_GII" -eq 60
test "$N_JSON" -eq 60
test "$N_F32" -eq 18
test "$N_LOUD" -eq 6
test -s "$OUT_SYNTH/EXPECTED.md"

(
  cd "$OUT_SYNTH"
  rm -f SHA256SUMS
  find . -type f ! -name 'SHA256SUMS' | sed 's|^\./||' | LC_ALL=C sort | while IFS= read -r rel; do
    sha256sum "$rel"
  done > SHA256SUMS
  sha256sum -c SHA256SUMS > /dev/null
)

ELAPSED_SEC="$SECONDS"
FINISHED_ISO="$(date --iso-8601=seconds)"
EXPECTED_SHA="$(sha256sum "$OUT_SYNTH/EXPECTED.md" | cut -d' ' -f1)"
SUMS_SHA="$(sha256sum "$OUT_SYNTH/SHA256SUMS" | cut -d' ' -f1)"

{
  echo "status=ESTABLISHED"
  echo "job_id=${SLURM_JOB_ID}"
  echo "job_name=${SLURM_JOB_NAME:-a3-q1-laneA-synth}"
  echo "node=${SLURMD_NODENAME:-unknown}"
  echo "partition=${SLURM_JOB_PARTITION:-unknown}"
  echo "qos=${SLURM_JOB_QOS:-unknown}"
  echo "source_commit=${EXPECTED_COMMIT}"
  echo "cxx_version=${CXX_VER}"
  echo "started=${STARTED_ISO}"
  echo "finished=${FINISHED_ISO}"
  echo "elapsed_seconds=${ELAPSED_SEC}"
  echo "n_func_gii=${N_GII}"
  echo "n_sidecar_json=${N_JSON}"
  echo "n_pred_f32=${N_F32}"
  echo "n_loud_txt=${N_LOUD}"
  echo "expected_md_sha256=${EXPECTED_SHA}"
  echo "sha256sums_sha256=${SUMS_SHA}"
} | tee "$RECEIPT_DIR/synthetic-job-${SLURM_JOB_ID}.txt"
