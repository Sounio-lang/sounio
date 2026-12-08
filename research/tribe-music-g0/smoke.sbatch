#!/usr/bin/env bash
# TRIBE G0 smoke gate. SOURCE_COMMIT is replaced with the immutable code commit
# before submission; the streamed script itself is not part of the fetched tree.
#
# Pre-registered predictions (written before execution):
# G-P1: E_O recovers intrinsic I_diff; median bias is within +/-10% in every cell.
# G-P2: E_L bias versus intrinsic+idiosyncratic truth is negative and grows with R.
# G-P3: at r=0.3 and a_i>0, E_T is below corrected E_L in every cell.
# Model behind G-P2: E_L subtracts other-subject intrinsic fluctuations (~Sigma/16);
# two subjects share 3 of 4 others, injecting between-subject similarity.
#
# Smoke: cells 0 (P=100) and 31 (P=200), five replicates each, both languages.
#SBATCH --job-name=tribe-g0-smoke
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --array=0-1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --output=/orangefs/training/claude/tribe-music-g0/codex/smoke/slurm-%A_%a.out
#SBATCH --error=/orangefs/training/claude/tribe-music-g0/codex/smoke/slurm-%A_%a.err

set -euo pipefail

SOURCE_COMMIT=1436b105470f3ec49cb3f664e6db6108ae72aa13
REMOTE=https://github.com/Sounio-lang/sounio.git
OUT=/orangefs/training/claude/tribe-music-g0/codex/smoke/${SLURM_ARRAY_TASK_ID}
SCRATCH=/tmp/tribe-music-g0-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}
mkdir -p "$OUT" "$SCRATCH/home"
export HOME="$SCRATCH/home"
trap 'rm -rf "$SCRATCH"' EXIT

git init -q "$SCRATCH/repo"
cd "$SCRATCH/repo"
git remote add origin "$REMOTE"
git fetch --depth 1 origin "$SOURCE_COMMIT"
git checkout --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$SOURCE_COMMIT"
printf 'G0_SMOKE_RECEIPT\tcommit=%s\tnode=%s\tpartition=%s\tqos=%s\n' "$SOURCE_COMMIT" "${SLURMD_NODENAME:-unknown}" "${SLURM_JOB_PARTITION:-unknown}" "${SLURM_JOB_QOS:-unknown}" > "$OUT/job.receipt"

CXX_BIN="${CXX_BIN:-$(command -v c++ || command -v clang++ || true)}"
test -n "$CXX_BIN"
printf 'compiler=%s\n' "$CXX_BIN" > "$OUT/compiler.receipt"
"$CXX_BIN" -std=c++23 -O2 -Wall -Wextra -pedantic research/tribe-music-g0/g0_twin.cpp -o "$SCRATCH/g0_cpp"
./bin/souc check research/tribe-music-g0/g0_sounio.sio > "$OUT/sounio.check.log" 2>&1
./bin/souc compile research/tribe-music-g0/g0_sounio.sio -o "$SCRATCH/g0_sounio" > "$OUT/sounio.compile.log" 2>&1

if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then CELL=0; else CELL=31; fi
CPP_OUT="$OUT/cell-${CELL}.cpp.tsv"
SIO_OUT="$OUT/cell-${CELL}.sio.tsv"
/usr/bin/time -f 'elapsed=%e maxrss_kb=%M' env G0_CELL="$CELL" G0_REPS=5 "$SCRATCH/g0_cpp" > "$CPP_OUT" 2> "$OUT/cell-${CELL}.cpp.time"
/usr/bin/time -f 'elapsed=%e maxrss_kb=%M' env G0_CELL="$CELL" G0_REPS=5 "$SCRATCH/g0_sounio" > "$SIO_OUT" 2> "$OUT/cell-${CELL}.sio.time"
"$SCRATCH/g0_cpp" --compare "$SIO_OUT" "$CPP_OUT" > "$OUT/cell-${CELL}.agreement"
sha256sum "$CPP_OUT" "$SIO_OUT" "$OUT/cell-${CELL}.agreement" > "$OUT/SHA256SUMS.txt"

exit 0
# CA_BUNDLE_APPEND_BELOW
