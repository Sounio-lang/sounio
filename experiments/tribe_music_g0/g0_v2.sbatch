#!/usr/bin/env bash
#SBATCH --job-name=tribe-g0-agy-v2
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --array=0-11%12
#SBATCH --cpus-per-task=8
#SBATCH --mem=6G
#SBATCH --time=06:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music-g0/agy/v2/logs/tribe-g0-agy-v2-%A_%a.out
#SBATCH --error=/orangefs/training/claude/tribe-music-g0/agy/v2/logs/tribe-g0-agy-v2-%A_%a.err
#
# G0 v2 compute array: the six G-P1 failures plus the six smallest-q cells,
# 200 replicates per cell, with the original seed(cell_id,rep_id) unchanged.
# Predictions were pre-registered before execution:
#   V2-P1: |median bias(E_O,T_B)| < 1% in every selected cell.
#   V2-P2: Spearman rho(|E_O bias vs original truth|, q) > 0.8, and
#          (T_A-T_B) > (truth_intr-T_A) in every selected cell with q > 0.5.
#   V2-P3: E_L held-out correction against T_B passes <=10%, and G-P3 holds.
#   G-P2 is an anomaly carried forward for reporting only; it is not re-predicted.
#
# T_A and T_B are opt-in v2 columns; the default simulator remains the v1 path.

set -uo pipefail
HEAD_C="96241c39ebbdbc0674ad84a033ce881185c30901"
REMOTE="https://github.com/Sounio-lang/sounio.git"
BRANCH="research/tribe-music-g0-agy"
CELLS=(2 6 11 15 20 24 29 33 38 42 47 51)
JOB="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
CELL="${CELLS[$TASK]}"
WORK="/tmp/tribe-g0-agy-v2-${JOB}_${TASK}"
BASE="/orangefs/training/claude/tribe-music-g0/agy/v2"
OUT="$BASE/shards"
SELF="$0"

die() { echo "BLOCKED: $*" >&2; exit 2; }
mkdir -p "$WORK/home" "$WORK/w" "$OUT" || die mkdir
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache"
ulimit -s unlimited 2>/dev/null || true
CA="$WORK/ca.crt"
awk 'f { print } /^__CA_BUNDLE__$/ { f = 1 }' "$SELF" > "$CA"
grep -q 'BEGIN CERTIFICATE' "$CA" 2>/dev/null || cp /etc/ssl/certs/ca-certificates.crt "$CA" 2>/dev/null || die no-ca

D="$WORK/src"
git init -q "$D" || die git-init
( git -C "$D" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "$HEAD_C" \
  || git -C "$D" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "refs/heads/$BRANCH" ) > "$WORK/fetch.log" 2>&1 || die git-fetch
git -C "$D" -c advice.detachedHead=false checkout -q --detach "$HEAD_C" > "$WORK/checkout.log" 2>&1 || die git-checkout
[[ "$(git -C "$D" rev-parse HEAD)" == "$HEAD_C" ]] || die head-mismatch
cd "$D" || die cd-source
bash scripts/lib/materialize_madaros_prebuilt.sh > "$WORK/materialize.log" 2>&1 || die materialize
export SOUNIO_STDLIB_PATH="$D/stdlib"
./bin/souc compile experiments/tribe_music_g0/g0_sim.sio -o "$WORK/g0_sim_sio" > "$WORK/build-sio.log" 2>&1 || die build-sio
if command -v g++ >/dev/null 2>&1; then
  CXX=(g++)
elif command -v clang++ >/dev/null 2>&1; then
  CXX=(clang++)
elif [[ -x /orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig ]]; then
  export ZIG_GLOBAL_CACHE_DIR="$WORK/zig-cache" ZIG_LOCAL_CACHE_DIR="$WORK/zig-local-cache"
  CXX=(/orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig c++)
else
  die no-cxx
fi
"${CXX[@]}" -std=c++23 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror experiments/tribe_music_g0/g0_sim.cpp -o "$WORK/g0_sim_cpp" > "$WORK/build-cpp.log" 2>&1 || die build-cpp

run_range() {
  local bin="$1" start="$2" end="$3" out="$4"
  "$bin" --no-header --v2 --cell "$CELL" --rep-start "$start" --rep-end "$end" > "$out" || return 1
}
pids=()
for w in 0 1 2 3 4 5 6 7; do
  r0=$((w * 25)); r1=$((r0 + 25))
  (
    run_range "$WORK/g0_sim_sio" "$r0" "$r1" "$WORK/w/sio_${w}.tsv" || exit 1
    run_range "$WORK/g0_sim_cpp" "$r0" "$r1" "$WORK/w/cpp_${w}.tsv" || exit 1
  ) &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || die worker-fail; done

: > "$WORK/sio.tsv"
: > "$WORK/cpp.tsv"
for w in 0 1 2 3 4 5 6 7; do cat "$WORK/w/sio_${w}.tsv" >> "$WORK/sio.tsv"; cat "$WORK/w/cpp_${w}.tsv" >> "$WORK/cpp.tsv"; done
[[ "$(wc -l < "$WORK/sio.tsv")" -eq 200 ]] || die sio-rowcount
[[ "$(wc -l < "$WORK/cpp.tsv")" -eq 200 ]] || die cpp-rowcount
cp "$WORK/sio.tsv" "$OUT/cell_${CELL}_sio.tsv.tmp" && mv "$OUT/cell_${CELL}_sio.tsv.tmp" "$OUT/cell_${CELL}_sio.tsv" || die publish-sio
cp "$WORK/cpp.tsv" "$OUT/cell_${CELL}_cpp.tsv.tmp" && mv "$OUT/cell_${CELL}_cpp.tsv.tmp" "$OUT/cell_${CELL}_cpp.tsv" || die publish-cpp
exit 0
__CA_BUNDLE__
