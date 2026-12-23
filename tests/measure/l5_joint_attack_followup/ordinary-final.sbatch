#!/usr/bin/env bash
#SBATCH --job-name=l5-ordinary-final
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/l5-joint-differences-fix/ordinary-final-%j.log
set -euo pipefail
head_commit=21ed041f72b765ca4cc9a799fa947de76234b001
base_commit=0f93764775b6e17d924ef69e8abf16b4488da037
cleanup_commit=f7d35f05f72f3a5929a8e8691df5169ce764e4d9
out=/orangefs/training/claude/l5-joint-differences-fix/ordinary-final-$SLURM_JOB_ID
work=/tmp/l5-ordinary-final-$SLURM_JOB_ID
mkdir -p "$out" "$work/home" "$work/tmp" "$work/data" "$work/build"
exec > "$out/driver.log" 2>&1
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache" LC_ALL=C
git init -q "$work/src"
cd "$work/src"
git fetch -q --depth 1000 --no-tags https://github.com/Sounio-lang/sounio.git refs/heads/fix/l5-joint-differences
git -c advice.detachedHead=false checkout -q --detach "$head_commit"
test "$(git rev-parse HEAD)" = "$head_commit"
CXX=$(command -v g++ || command -v c++ || command -v clang++)
depdir=/orangefs/training/claude/l5-joint-near-identical/deps/unpacked/usr
"$CXX" -std=c++23 -O2 -Wall -Wextra -pedantic tests/measure/l5_joint_attack_followup/ordinary.cpp -I"$depdir/include" -o "$work/build/ordinary" "$depdir/lib/x86_64-linux-gnu/libgmp.a"
"$work/build/ordinary" generate "$work/data"
cp "$work/data"/reference.tsv "$out/"
cp "$work/data"/ordinary_*.sio "$out/"
cd "$work/src"
git fetch -q --depth 1000 --no-tags https://github.com/Sounio-lang/sounio.git refs/heads/fix/l5-joint-differences
for pair in base:$base_commit cleanup:$cleanup_commit head:$head_commit; do
  name=$(printf '%s' "$pair" | cut -d: -f1)
  commit=$(printf '%s' "$pair" | cut -d: -f2)
  git -c advice.detachedHead=false checkout -q --detach "$commit"
  test "$(git rev-parse HEAD)" = "$commit"
  printf '%s\n' "$commit" > "$out/$name.commit"
  export SOUNIO_STDLIB_PATH="$PWD/stdlib"
  export SOUNIO_MADAROS_NOCACHE=1
  : > "$work/data/$name-output.tsv"
  : > "$out/$name-check.log"
  for source in "$work/data"/ordinary_*.sio; do
    ./bin/souc check "$source" >> "$out/$name-check.log" 2>&1
    log="$work/data/$name-$(basename "$source" .sio).run.log"
    ./bin/souc run "$source" > "$log" 2>&1
    grep '^ORD[[:space:]]' "$log" >> "$work/data/$name-output.tsv"
  done
  cp "$work/data/$name-output.tsv" "$out/"
  cp "$work/data"/$name-ordinary_*.run.log "$out/"
  "$work/build/ordinary" analyze "$work/data/reference.tsv" "$work/data/$name-output.tsv" "$out/$name-report.txt"
done
find "$out" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > "$out/SHA256SUMS"
sacct -X -j "$SLURM_JOB_ID" --format=JobID,State,Elapsed,MaxRSS,NodeList,AllocTRES -P > "$out/slurm-accounting.txt" || true
printf 'COMPLETED %s\n' "$SLURM_JOB_ID" > "$out/COMPLETED"
