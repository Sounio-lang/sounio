#!/usr/bin/env bash
#SBATCH --job-name=tribe-g0-agy-full
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --array=0-15%16
#SBATCH --cpus-per-task=8
#SBATCH --mem=6G
#SBATCH --time=06:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/tribe-g0-agy-full-%A_%a.log
#
# Station G0 (TRIBE music demo) — Full Grid (54 cells @ P=100 + cell 54 @ P=200,
# 200 replicates/cell = 11,000 replicates, BOTH Sounio and C++23 twins).
#
# ==============================================================================
# SMOKE TIMING EXTRAPOLATION (from completed Slurm smoke job 36277 on dl380)
# ==============================================================================
# Observed in job 36277 (dl380-dl380-proxmox, commit e802303123ac):
#   - Build (Madaros materialize + 2 Sounio + 2 C++23 binaries): 28 s
#   - 1 replicate (P=100, uncontended): Sounio 54.40 s, C++23 1.10 s (total 55.5 s)
#   - 9 parallel replicates on 10 CPUs: 96.08 s (~95 s/rep/core loaded on dl380)
#   - Smoke agreement (10 reps, 740 values): max_rel_wb = 7.054e-15,
#     max_rel_net = 9.910e-15, max_rel_obs = 4.946e-15 (PASS, <= 1e-9).
#   - MaxRSS: 2.05 GB (peak during compiler step; workers < 90 MB each).
#
# Full-grid work & wall-time extrapolation:
#   - Tasks 0..14: 720 P=100 replicates/task = 90 reps/core on 8 CPUs
#     -> 1.39 h (at 55.5 s/rep) to 2.38 h (at 95 s/rep loaded).
#   - Task 15: 200 P=200 replicates = 25 reps/core on 8 CPUs (~4x P=100 cost)
#     -> 1.54 h (uncontended) to 2.64 h (loaded).
#   - Total wall time across 16 array tasks (throttle 16 <= 16, 128 CPUs total):
#     ~1.6 - 2.7 hours. TimeLimit=06:00:00 provides >2.2x safety margin.
#
# ==============================================================================
# PRE-REGISTERED PREDICTIONS & ANALYTICAL MODEL (carried from smoke header)
# ==============================================================================
# Coordinator predictions:
#   G-P1: E_O recovers intrinsic I_diff, median bias within +/-10% of truth,
#         every cell.
#   G-P2: E_L bias vs (intrinsic + idiosyncratic) truth is negative and grows
#         monotonically with R.
#   G-P3: at r = 0.3, I_diff(E_T) < bias-corrected I_diff(E_L) in every cell
#         with a_i > 0.
#   Coordinator model behind P2: E_L subtracts other subjects' intrinsic
#         fluctuations (~Sigma/16); any two subjects share 3 of 4 others,
#         injecting between-subject similarity and lowering I_diff.
#
# Agent (agy) pre-run predictions & analytical disagreements:
#   1. DISAGREE with G-P1 ("every cell within +/-10%"):
#      E_O will exhibit systematic negative bias exceeding -10% in low-R /
#      high-a_i cells (e.g. R=0.5, a_i=1.0: var(eps)=0.625 > var(x_s)=0.5)
#      and/or high-R / a_i=0 cells (EIV attenuation lambda ~ 0.52 leaves ~23%
#      of shared evoked e in R_{E_O}).
#   2. PARTIAL DISAGREEMENT / NUANCE on G-P2:
#      E_L bias vs (x_s + a_i*i_s) will be strictly negative in all 54 cells,
#      but white-noise ratio var(eps_s)/var(x_s + a_i*i_s) = 0.25*(1 + 1/(R +
#      a_i^2)) decreases with R, competing against growing intrinsic leakage;
#      monotonicity with R may fail in low-a_i slices if noise attenuation
#      dominates over 1/16 intrinsic leakage.
#   3. AGREE with G-P3:
#      At r=0.3, E_T leaves 1 - r^2 = 91% of shared evoked e, suppressing
#      I_diff(E_T) well below bias-corrected I_diff(E_L) whenever a_i > 0.
#
# Pre-registered observable-only E_L correction model:
#   Features (strictly observable from y_s and R_{E_L}):
#     [1, I_EL, O_EL, eta_w, eta_i, q_leak, rho_1]
#   7-parameter OLS fit on 27 even-indexed P=100 cells, validated on 27
#   odd-indexed held-out cells (+ P=200 cell 54).
# ==============================================================================

set -uo pipefail
HEAD_C="e802303123ac00b272a536e42baedeba71ea3be2"
REMOTE="https://github.com/Sounio-lang/sounio.git"
BRANCH="research/tribe-music-g0-agy"
JOB="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
WORK="/tmp/tribe-g0-agy-full-${JOB}_${TASK}"
OUT="/orangefs/training/claude/tribe-music-g0/agy/shards"
SELF="$0"

rec() {
  srun --ntasks=1 --cpus-per-task=1 --mem=0 --gres=none \
    --job-name="$(printf '%s' "$1" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-120)" \
    true < /dev/null > /dev/null 2>&1 || true
}
die() {
  rec "r-t${TASK}-abort-$(printf '%s' "$*" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-70)"
  mkdir -p "$OUT/logs" 2>/dev/null || true
  cp "$WORK/"*.log "$OUT/logs/" 2>/dev/null || true
  exit 2
}

mkdir -p "$WORK/home" "$WORK/w" "$OUT" || die "mkdir"
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache"
ulimit -s unlimited 2>/dev/null || true

CA="$WORK/ca.crt"
awk 'f { print } /^__CA_BUNDLE__$/ { f = 1 }' "$SELF" > "$CA"
grep -q 'BEGIN CERTIFICATE' "$CA" 2>/dev/null || cp /etc/ssl/certs/ca-certificates.crt "$CA" 2>/dev/null || die "no-ca"

rec "r-t${TASK}-node-$(hostname | cut -c1-35)"
rec "r-t${TASK}-head-${HEAD_C:0:12}"

D="$WORK/src"
git init -q "$D" || die "git-init"
( git -C "$D" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "$HEAD_C" \
  || git -C "$D" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "refs/heads/$BRANCH" ) \
  > "$WORK/git-fetch-${TASK}.log" 2>&1 || die "git-fetch"
git -C "$D" -c advice.detachedHead=false checkout -q --detach "$HEAD_C" > "$WORK/git-co-${TASK}.log" 2>&1 || die "git-checkout"
[[ "$(git -C "$D" rev-parse HEAD)" == "$HEAD_C" ]] || die "head-mismatch"

cd "$D" || die "cd-src"
t_b0=$SECONDS
bash scripts/lib/materialize_madaros_prebuilt.sh > "$WORK/materialize-${TASK}.log" 2>&1 || die "materialize"
export SOUNIO_STDLIB_PATH="$D/stdlib"
./bin/souc compile experiments/tribe_music_g0/g0_sim.sio -o "$WORK/g0_sim_sio" > "$WORK/build-sim-sio-${TASK}.log" 2>&1 || die "build-sim-sio"
./bin/souc compile experiments/tribe_music_g0/g0_analyze.sio -o "$WORK/g0_analyze_sio" > "$WORK/build-ana-sio-${TASK}.log" 2>&1 || die "build-ana-sio"

if command -v g++ >/dev/null 2>&1; then
  CXX_CMD=(g++)
elif command -v clang++ >/dev/null 2>&1; then
  CXX_CMD=(clang++)
elif [[ -x /orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig ]]; then
  export ZIG_GLOBAL_CACHE_DIR="$WORK/zig-cache" ZIG_LOCAL_CACHE_DIR="$WORK/zig-local-cache"
  CXX_CMD=(/orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig c++)
else
  die "no-cxx"
fi
"${CXX_CMD[@]}" -std=c++23 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
  experiments/tribe_music_g0/g0_sim.cpp -o "$WORK/g0_sim_cpp" > "$WORK/build-sim-cpp-${TASK}.log" 2>&1 || die "build-sim-cpp"
rec "r-t${TASK}-build-ok-s$((SECONDS - t_b0))"

run_flat_range() {
  local bin="$1" g0="$2" g1="$3" outf="$4"
  : > "$outf"
  local g="$g0"
  while (( g < g1 )); do
    local cid=$(( g / 200 ))
    local r0=$(( g % 200 ))
    local cell_end=$(( (cid + 1) * 200 ))
    local stop=$(( g1 < cell_end ? g1 : cell_end ))
    local r1=$(( stop - cid * 200 ))
    "$bin" --no-header --cell "$cid" --rep-start "$r0" --rep-end "$r1" >> "$outf" || return 1
    g="$stop"
  done
}

t_run0=$SECONDS
pids=()
if (( TASK < 15 )); then
  # 720 P=100 replicates per task across 8 workers (90 reps/worker)
  task_g0=$(( TASK * 720 ))
  expected_rows=720
  for w in 0 1 2 3 4 5 6 7; do
    wg0=$(( task_g0 + w * 90 ))
    wg1=$(( wg0 + 90 ))
    (
      run_flat_range "$WORK/g0_sim_sio" "$wg0" "$wg1" "$WORK/w/sio_${w}.tsv" || exit 1
      run_flat_range "$WORK/g0_sim_cpp" "$wg0" "$wg1" "$WORK/w/cpp_${w}.tsv" || exit 1
    ) &
    pids+=($!)
  done
else
  # Task 15: cell 54 (P=200), 200 replicates across 8 workers (25 reps/worker)
  expected_rows=200
  for w in 0 1 2 3 4 5 6 7; do
    r0=$(( w * 25 ))
    r1=$(( r0 + 25 ))
    (
      "$WORK/g0_sim_sio" --no-header --cell 54 --rep-start "$r0" --rep-end "$r1" > "$WORK/w/sio_${w}.tsv" || exit 1
      "$WORK/g0_sim_cpp" --no-header --cell 54 --rep-start "$r0" --rep-end "$r1" > "$WORK/w/cpp_${w}.tsv" || exit 1
    ) &
    pids+=($!)
  done
fi

for pid in "${pids[@]}"; do
  wait "$pid" || die "worker-fail"
done
t_run_sec=$((SECONDS - t_run0))

cat "$WORK/w/sio_"[0-7].tsv > "$WORK/sio_task_${TASK}.tsv" || die "cat-sio"
cat "$WORK/w/cpp_"[0-7].tsv > "$WORK/cpp_task_${TASK}.tsv" || die "cat-cpp"

n_sio=$(wc -l < "$WORK/sio_task_${TASK}.tsv")
n_cpp=$(wc -l < "$WORK/cpp_task_${TASK}.tsv")
[[ "$n_sio" -eq "$expected_rows" && "$n_cpp" -eq "$expected_rows" ]] || die "rowcount-${n_sio}-${n_cpp}-exp${expected_rows}"

# Per-task Sounio vs C++23 agreement check
"$WORK/g0_analyze_sio" --sio "$WORK/sio_task_${TASK}.tsv" --cpp "$WORK/cpp_task_${TASK}.tsv" --mode smoke \
  > "$WORK/ana_task_${TASK}.txt" 2>&1; rc_agr=$?
agr_line=$(grep '^AGREEMENT' "$WORK/ana_task_${TASK}.txt" | head -1)
max_wb=$(printf '%s' "$agr_line" | grep -o 'max_rel_wb=[^[:space:]]*' | cut -d= -f2)
max_net=$(printf '%s' "$agr_line" | grep -o 'max_rel_net=[^[:space:]]*' | cut -d= -f2)
verdict=$(printf '%s' "$agr_line" | grep -o 'verdict=[^[:space:]]*' | cut -d= -f2)
rec "r-t${TASK}-s${t_run_sec}-rows${n_sio}-agr-${verdict:-ERR}-wb-${max_wb:-x}-net-${max_net:-x}"
[[ "$rc_agr" -eq 0 ]] || die "agreement-fail"

# Atomic stage to CephFS
cp "$WORK/sio_task_${TASK}.tsv" "$OUT/sio_task_${TASK}.tsv.tmp" && mv "$OUT/sio_task_${TASK}.tsv.tmp" "$OUT/sio_task_${TASK}.tsv" || die "copy-sio"
cp "$WORK/cpp_task_${TASK}.tsv" "$OUT/cpp_task_${TASK}.tsv.tmp" && mv "$OUT/cpp_task_${TASK}.tsv.tmp" "$OUT/cpp_task_${TASK}.tsv" || die "copy-cpp"
cp "$WORK/ana_task_${TASK}.txt" "$OUT/ana_task_${TASK}.txt" || die "copy-ana"
rec "r-t${TASK}-done"
exit 0
__CA_BUNDLE__
