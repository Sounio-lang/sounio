#!/usr/bin/env bash
#SBATCH --job-name=tribe-g0-agy-merge
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/tribe-g0-agy-merge-%j.log
#
# Station G0 (TRIBE music demo) — Merge 16 full-grid shards & run BOTH Sounio
# and C++23 full analyzers (agreement, per-cell tables, E_L correction fit &
# odd-cell validation, G-P1/G-P2/G-P3, PASS/FAIL gate, SHA256SUMS).
# Submit with --dependency=afterok:<full_array_job_id>.

set -uo pipefail
HEAD_C="e802303123ac00b272a536e42baedeba71ea3be2"
REMOTE="https://github.com/Sounio-lang/sounio.git"
BRANCH="research/tribe-music-g0-agy"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/tribe-g0-agy-merge-$JOB"
BASE="/orangefs/training/claude/tribe-music-g0/agy"
SHARDS="$BASE/shards"
SELF="$0"

rec() {
  srun --ntasks=1 --cpus-per-task=1 --mem=0 --gres=none \
    --job-name="$(printf '%s' "$1" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-120)" \
    true < /dev/null > /dev/null 2>&1 || true
}
die() {
  rec "r-merge-abort-$(printf '%s' "$*" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-70)"
  cp "$WORK/"*.log "$BASE/" 2>/dev/null || true
  exit 2
}

mkdir -p "$WORK/home" || die "mkdir"
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache"
ulimit -s unlimited 2>/dev/null || true

CA="$WORK/ca.crt"
awk 'f { print } /^__CA_BUNDLE__$/ { f = 1 }' "$SELF" > "$CA"
grep -q 'BEGIN CERTIFICATE' "$CA" 2>/dev/null || cp /etc/ssl/certs/ca-certificates.crt "$CA" 2>/dev/null || die "no-ca"

rec "r-merge-node-$(hostname | cut -c1-35)"

D="$WORK/src"
git init -q "$D" || die "git-init"
( git -C "$D" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "$HEAD_C" \
  || git -C "$D" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "refs/heads/$BRANCH" ) \
  > "$WORK/merge-fetch.log" 2>&1 || die "git-fetch"
git -C "$D" -c advice.detachedHead=false checkout -q --detach "$HEAD_C" > "$WORK/merge-co.log" 2>&1 || die "git-checkout"
[[ "$(git -C "$D" rev-parse HEAD)" == "$HEAD_C" ]] || die "head-mismatch"

cd "$D" || die "cd-src"
bash scripts/lib/materialize_madaros_prebuilt.sh > "$WORK/merge-materialize.log" 2>&1 || die "materialize"
export SOUNIO_STDLIB_PATH="$D/stdlib"
./bin/souc compile experiments/tribe_music_g0/g0_analyze.sio -o "$WORK/g0_analyze_sio" > "$WORK/merge-build-sio.log" 2>&1 || die "build-ana-sio"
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
  experiments/tribe_music_g0/g0_analyze.cpp -o "$WORK/g0_analyze_cpp" > "$WORK/merge-build-cpp.log" 2>&1 || die "build-ana-cpp"

# Build header from smoke output (or construct canonical 74-col header)
head -n 1 "$BASE/smoke/smoke_sio.tsv" > "$WORK/full_sio.tsv" || die "header-sio"
head -n 1 "$BASE/smoke/smoke_cpp.tsv" > "$WORK/full_cpp.tsv" || die "header-cpp"

for t in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
  [[ -s "$SHARDS/sio_task_${t}.tsv" && -s "$SHARDS/cpp_task_${t}.tsv" ]] || die "missing-shard-${t}"
  cat "$SHARDS/sio_task_${t}.tsv" >> "$WORK/full_sio.tsv"
  cat "$SHARDS/cpp_task_${t}.tsv" >> "$WORK/full_cpp.tsv"
done

n_sio=$(( $(wc -l < "$WORK/full_sio.tsv") - 1 ))
n_cpp=$(( $(wc -l < "$WORK/full_cpp.tsv") - 1 ))
[[ "$n_sio" -eq 11000 && "$n_cpp" -eq 11000 ]] || die "merged-rows-${n_sio}-${n_cpp}"
rec "r-merge-rows-${n_sio}"

"$WORK/g0_analyze_sio" --sio "$WORK/full_sio.tsv" --cpp "$WORK/full_cpp.tsv" --mode full \
  > "$WORK/full_analyze_sio.txt" 2>&1; rc_sio=$?
"$WORK/g0_analyze_cpp" --sio "$WORK/full_sio.tsv" --cpp "$WORK/full_cpp.tsv" --mode full \
  > "$WORK/full_analyze_cpp.txt" 2>&1; rc_cpp=$?

agr=$(grep '^AGREEMENT' "$WORK/full_analyze_sio.txt" | head -1)
gp1=$(grep '^PRED_GP1' "$WORK/full_analyze_sio.txt" | head -1)
gp2=$(grep '^PRED_GP2' "$WORK/full_analyze_sio.txt" | head -1)
gp3=$(grep '^PRED_GP3' "$WORK/full_analyze_sio.txt" | head -1)
elc=$(grep '^EL_CORRECTION_SUMMARY' "$WORK/full_analyze_sio.txt" | head -1)
gate=$(grep '^GATE_VERDICT' "$WORK/full_analyze_sio.txt" | head -1)

rec "r-full-agr-$(printf '%s' "$agr" | grep -o 'verdict=[^[:space:]]*')-wb-$(printf '%s' "$agr" | grep -o 'max_rel_wb=[^[:space:]]*')"
rec "r-full-$(printf '%s' "$gp1" | tr '\t' '_')"
rec "r-full-$(printf '%s' "$gp2" | tr '\t' '_')"
rec "r-full-$(printf '%s' "$gp3" | tr '\t' '_')"
rec "r-full-$(printf '%s' "$elc" | grep -o 'val_pass10=[^[:space:]]*')-$(printf '%s' "$elc" | grep -o 'max_val_rel=[^[:space:]]*')"
rec "r-full-$(printf '%s' "$gate" | tr '\t' '_')"

cp "$WORK/full_sio.tsv" "$WORK/full_cpp.tsv" \
   "$WORK/full_analyze_sio.txt" "$WORK/full_analyze_cpp.txt" \
   "$BASE/" || die "copy-final"
( cd "$BASE" && sha256sum full_sio.tsv full_cpp.tsv full_analyze_sio.txt full_analyze_cpp.txt smoke/smoke_sio.tsv smoke/smoke_cpp.tsv smoke/smoke_analyze_sio.txt smoke/smoke_analyze_cpp.txt > SHA256SUMS ) || die "sha256"

rec "r-merge-done-rc${rc_sio}_${rc_cpp}"
[[ "$rc_sio" -eq 0 && "$rc_cpp" -eq 0 ]] || exit 2
exit 0
__CA_BUNDLE__
