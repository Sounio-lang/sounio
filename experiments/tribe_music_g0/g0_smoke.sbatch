#!/usr/bin/env bash
#SBATCH --job-name=tribe-g0-agy-smoke
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=10
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/tribe-g0-agy-smoke-%j.log
#
# Station G0 (TRIBE music demo) — Smoke Job (2 cells x 5 reps, Sounio + C++23)
# Cells: 13 (P=100, r=0.3, a_i=0.5, R=1.0, rho=0.3) and
#        44 (P=100, r=0.3, a_i=1.0, R=2.0, rho=0.6).
#
# ==============================================================================
# PRE-REGISTERED PREDICTIONS & ANALYTICAL MODEL (registered before any run)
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
#      high-a_i cells (e.g. R=0.5, a_i=1.0) and/or high-R / a_i=0 cells:
#      (a) ground truth x_s has zero white noise while y_s includes eps_s with
#          var(eps_s) = 0.25*(1 + a_i^2 + R) (at R=0.5, a_i=1: var(eps)=0.625 >
#          var(x_s)=0.5, attenuating FC SNR relative to noiseless x_s);
#      (b) errors-in-variables attenuation lambda = sigma_v^2/(sigma_v^2 +
#          sigma_w^2/3) leaves (1-lambda)^2*sigma_v^2 of shared evoked e in
#          R_{E_O} (at a_i=0, R=2: lambda ~ 0.52, leaving ~23% of shared e).
#   2. PARTIAL DISAGREEMENT / NUANCE on G-P2:
#      E_L bias vs (x_s + a_i*i_s) will be strictly negative in all 54 cells
#      (other-subject intrinsic leakage gamma_L^2/16 * Sigma_{-s}, idiosyncratic
#      evoked leakage gamma_L^2/16 * a_i^2 * Sigma_{i,-s}, leftover shared e
#      (1-gamma_L)^2 * Sigma_e, plus white noise eps_s). However, white-noise
#      ratio var(eps_s)/var(x_s + a_i*i_s) = 0.25*(1 + 1/(R + a_i^2)) DECREASES
#      with R, competing against growing intrinsic leakage; monotonicity in R
#      may therefore fail in low-a_i slices if white-noise attenuation dominates.
#   3. AGREE with G-P3:
#      At r=0.3, E_T leaves 1 - r^2 = 91% of shared evoked e, suppressing
#      I_diff(E_T) well below bias-corrected I_diff(E_L) whenever a_i > 0.
#   4. Smoke agreement prediction:
#      Sounio vs C++23 twin (same xoshiro256** seeds, same summation order)
#      will agree to <= 1e-12 relative (well below the 1e-9 threshold) on every
#      whole-brain and per-network I_diff across all 10 smoke replicates.
#
# Pre-registered observable-only E_L correction model (for full grid):
#   Features (strictly observable from y_s and R_{E_L}):
#     [1, I_EL, O_EL, eta_w, eta_i, q_leak, rho_1]
#   OLS fit on 27 even-indexed P=100 cells, validated on 27 odd-indexed held-out
#   cells (+ P=200 cell 54).
# ==============================================================================

set -uo pipefail
HEAD_C="e802303123ac00b272a536e42baedeba71ea3be2"
REMOTE="https://github.com/Sounio-lang/sounio.git"
BRANCH="research/tribe-music-g0-agy"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/tribe-g0-agy-smoke-$JOB"
OUT="/orangefs/training/claude/tribe-music-g0/agy/smoke"
SELF="$0"

rec() {
  srun --ntasks=1 --cpus-per-task=1 --mem=0 --gres=none \
    --job-name="$(printf '%s' "$1" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-120)" \
    true < /dev/null > /dev/null 2>&1 || true
}
die() {
  rec "r-abort-$(printf '%s' "$*" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-80)"
  cp "$WORK/"*.log "$OUT/" 2>/dev/null || true
  exit 2
}

mkdir -p "$WORK/home" "$WORK/shards" "$OUT" || die "mkdir"
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache"
ulimit -s unlimited 2>/dev/null || true

CA="$WORK/ca.crt"
awk 'f { print } /^__CA_BUNDLE__$/ { f = 1 }' "$SELF" > "$CA"
grep -q 'BEGIN CERTIFICATE' "$CA" 2>/dev/null || cp /etc/ssl/certs/ca-certificates.crt "$CA" 2>/dev/null || die "no-ca"

rec "r-node-$(hostname | cut -c1-40)"
rec "r-head-${HEAD_C:0:12}"

D="$WORK/src"
git init -q "$D" || die "git-init"
( git -C "$D" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "$HEAD_C" \
  || git -C "$D" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "refs/heads/$BRANCH" ) \
  > "$WORK/git-fetch.log" 2>&1 || die "git-fetch"
git -C "$D" -c advice.detachedHead=false checkout -q --detach "$HEAD_C" > "$WORK/git-co.log" 2>&1 || die "git-checkout"
[[ "$(git -C "$D" rev-parse HEAD)" == "$HEAD_C" ]] || die "head-mismatch"
rec "r-checkout-ok"

cd "$D" || die "cd-src"
t_b0=$SECONDS
bash scripts/lib/materialize_madaros_prebuilt.sh > "$WORK/materialize.log" 2>&1 || die "materialize-madaros"
export SOUNIO_STDLIB_PATH="$D/stdlib"
./bin/souc check experiments/tribe_music_g0/g0_sim.sio > "$WORK/check-sim.log" 2>&1 || die "check-sim"
./bin/souc check experiments/tribe_music_g0/g0_analyze.sio > "$WORK/check-ana.log" 2>&1 || die "check-ana"
./bin/souc compile experiments/tribe_music_g0/g0_sim.sio -o "$WORK/g0_sim_sio" > "$WORK/build-sim-sio.log" 2>&1 || die "build-sim-sio"
./bin/souc compile experiments/tribe_music_g0/g0_analyze.sio -o "$WORK/g0_analyze_sio" > "$WORK/build-ana-sio.log" 2>&1 || die "build-ana-sio"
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
  experiments/tribe_music_g0/g0_sim.cpp -o "$WORK/g0_sim_cpp" > "$WORK/build-sim-cpp.log" 2>&1 || die "build-sim-cpp"
"${CXX_CMD[@]}" -std=c++23 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
  experiments/tribe_music_g0/g0_analyze.cpp -o "$WORK/g0_analyze_cpp" > "$WORK/build-ana-cpp.log" 2>&1 || die "build-ana-cpp"
rec "r-build-ok-s$((SECONDS - t_b0))"

# 1. Uncontended single-replicate timing (cell 13, rep 0) for accurate extrapolation
t_c1=$(date +%s%3N)
"$WORK/g0_sim_cpp" --cell 13 --rep-start 0 --rep-end 1 > "$WORK/shards/cpp_13_0.tsv" || die "cpp-1rep"
t_c2=$(date +%s%3N)
t_s1=$(date +%s%3N)
"$WORK/g0_sim_sio" --cell 13 --rep-start 0 --rep-end 1 > "$WORK/shards/sio_13_0.tsv" || die "sio-1rep"
t_s2=$(date +%s%3N)
cpp_1rep_ms=$((t_c2 - t_c1))
sio_1rep_ms=$((t_s2 - t_s1))
rec "r-1rep-sio-${sio_1rep_ms}ms-cpp-${cpp_1rep_ms}ms"

# 2. Remaining 9 smoke replicates (cell 13 reps 1..4, cell 44 reps 0..4) in parallel across 10 CPUs
t_par0=$(date +%s%3N)
pids=()
for pair in "13 1" "13 2" "13 3" "13 4" "44 0" "44 1" "44 2" "44 3" "44 4"; do
  set -- $pair
  cid=$1; rid=$2
  (
    "$WORK/g0_sim_sio" --no-header --cell "$cid" --rep-start "$rid" --rep-end "$((rid + 1))" \
      > "$WORK/shards/sio_${cid}_${rid}.tsv"
    "$WORK/g0_sim_cpp" --no-header --cell "$cid" --rep-start "$rid" --rep-end "$((rid + 1))" \
      > "$WORK/shards/cpp_${cid}_${rid}.tsv"
  ) &
  pids+=($!)
done
for pid in "${pids[@]}"; do
  wait "$pid" || die "parallel-worker-fail"
done
t_par1=$(date +%s%3N)
rec "r-smoke-par9-ms$((t_par1 - t_par0))"

# 3. Assemble combined TSVs in deterministic order
cat "$WORK/shards/sio_13_0.tsv" > "$WORK/smoke_sio.tsv"
cat "$WORK/shards/cpp_13_0.tsv" > "$WORK/smoke_cpp.tsv"
for pair in "13 1" "13 2" "13 3" "13 4" "44 0" "44 1" "44 2" "44 3" "44 4"; do
  set -- $pair
  cid=$1; rid=$2
  cat "$WORK/shards/sio_${cid}_${rid}.tsv" >> "$WORK/smoke_sio.tsv"
  cat "$WORK/shards/cpp_${cid}_${rid}.tsv" >> "$WORK/smoke_cpp.tsv"
done

# 4. Run BOTH Sounio and C++23 analyzers and verify agreement
"$WORK/g0_analyze_sio" --sio "$WORK/smoke_sio.tsv" --cpp "$WORK/smoke_cpp.tsv" --mode smoke \
  > "$WORK/smoke_analyze_sio.txt" 2>&1; rc_sio=$?
"$WORK/g0_analyze_cpp" --sio "$WORK/smoke_sio.tsv" --cpp "$WORK/smoke_cpp.tsv" --mode smoke \
  > "$WORK/smoke_analyze_cpp.txt" 2>&1; rc_cpp=$?
diff -u "$WORK/smoke_analyze_cpp.txt" "$WORK/smoke_analyze_sio.txt" > "$WORK/smoke_ana_diff.txt" 2>&1; rc_diff=$?

agr_line=$(grep '^AGREEMENT' "$WORK/smoke_analyze_sio.txt" | head -1)
max_wb=$(printf '%s' "$agr_line" | grep -o 'max_rel_wb=[^[:space:]]*' | cut -d= -f2)
max_net=$(printf '%s' "$agr_line" | grep -o 'max_rel_net=[^[:space:]]*' | cut -d= -f2)
verdict=$(printf '%s' "$agr_line" | grep -o 'verdict=[^[:space:]]*' | cut -d= -f2)
rec "r-agr-${verdict:-ERR}-wb-${max_wb:-x}-net-${max_net:-x}-rc${rc_sio}_${rc_cpp}_diff${rc_diff}"

# 5. Stage outputs to CephFS + SHA256SUMS
cp "$WORK/smoke_sio.tsv" "$WORK/smoke_cpp.tsv" \
   "$WORK/smoke_analyze_sio.txt" "$WORK/smoke_analyze_cpp.txt" "$WORK/smoke_ana_diff.txt" \
   "$OUT/" || die "copy-out"
( cd "$OUT" && sha256sum smoke_sio.tsv smoke_cpp.tsv smoke_analyze_sio.txt smoke_analyze_cpp.txt > SHA256SUMS ) || die "sha256"
rec "r-done-smoke"

[[ "$rc_sio" -eq 0 && "$rc_cpp" -eq 0 && "$rc_diff" -eq 0 ]] || exit 2
exit 0
__CA_BUNDLE__
