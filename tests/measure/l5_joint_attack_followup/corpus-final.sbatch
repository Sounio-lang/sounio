#!/usr/bin/env bash
#SBATCH --job-name=l5-corpus-final
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/l5-joint-differences-fix/corpus-final-%j.log
set -euo pipefail
pin=21ed041f72b765ca4cc9a799fa947de76234b001
out=/orangefs/training/claude/l5-joint-differences-fix/corpus-final-$SLURM_JOB_ID
work=/tmp/l5-corpus-final-$SLURM_JOB_ID
mkdir -p "$out" "$work/home" "$work/tmp"
exec > "$out/driver.log" 2>&1
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache" LC_ALL=C
git init -q "$work/src"
cd "$work/src"
git fetch -q --depth 1000 --no-tags https://github.com/Sounio-lang/sounio.git refs/heads/fix/l5-joint-differences
git -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$pin"
printf '%s\n' "$pin" > "$out/head"
export SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_MADAROS_NOCACHE=1
./bin/souc --version > "$out/compiler-version"
rc=0
for shard in 0 1 2 3; do
  shardout="$out/shard-$shard"
  shardwork="$work/shard-$shard"
  mkdir -p "$shardout" "$shardwork"
  if bash scripts/ci/full_suite_partition.sh "$shard" "$shardwork/full-suite" > "$shardout/partition.log" 2>&1; then
    cp "$shardwork/full-suite/selected.list" "$shardout/selected.list"
    if bash scripts/run_sio_test_suite.sh --test-list "$shardwork/full-suite/selected.list" --format junit --jobs 2 > "$shardout/console.log" 2>&1; then
      printf 'PASS\n' > "$shardout/status"
    else
      printf 'FAIL\n' > "$shardout/status"
      rc=1
    fi
    if test -f test-results.xml; then mv test-results.xml "$shardout/test-results.xml"; fi
  else
    printf 'FAIL\n' > "$shardout/status"
    rc=1
  fi
done
find "$out" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > "$out/SHA256SUMS"
sacct -X -j "$SLURM_JOB_ID" --format=JobID,State,Elapsed,MaxRSS,NodeList,AllocTRES -P > "$out/slurm-accounting.txt" || true
if ((rc==0)); then printf 'PASS\n' > "$out/status"; else printf 'FAIL\n' > "$out/status"; fi
exit "$rc"
