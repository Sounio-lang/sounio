#!/usr/bin/env bash
#SBATCH --job-name=l5-attack-final
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/l5-joint-differences-fix/attack-final-%j.log
set -euo pipefail
pin=a31632b723
source_dir=/orangefs/training/claude/l5-joint-differences-fix/results/52768
out=/orangefs/training/claude/l5-joint-differences-fix/attack-final-$SLURM_JOB_ID
work=/tmp/l5-attack-final-$SLURM_JOB_ID
mkdir -p "$out" "$work/home" "$work/tmp" "$work/raw"
exec > "$out/driver.log" 2>&1
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache" LC_ALL=C
tar -xf /var/lib/cephfs-slurm/training/claude/l5-joint-differences-fix/source-a31632b723.tar -C "$work/src" --strip-components=1
cd "$work/src"
CXX=$(command -v g++ || command -v c++ || command -v clang++)
"$CXX" -std=c++23 -O2 -Wall -Wextra -pedantic tests/measure/l5_joint_attack_followup/attack_analyze.cpp -o "$work/attack_analyze"
printf '%s\n' "$pin" > "$out/head"
cp "$source_dir/manifest.tsv" "$source_dir/exact_reference.tsv" "$out/"
cp "$source_dir"/harnesses/*.sio "$out/"
: > "$work/all-out.tsv"
for source in "$source_dir"/harnesses/harness_*.sio; do
  name=$(basename "$source" .sio)
  ./bin/souc check "$source" > "$out/$name.check.log" 2>&1
  set +e
  ./bin/souc run "$source" > "$work/raw/$name.run.log" 2>&1
  rc=$?
  set -e
  printf '%s\t%s\n' "$name" "$rc" >> "$out/run-status.tsv"
  cp "$work/raw/$name.run.log" "$out/"
  grep '^OUT[[:space:]]' "$work/raw/$name.run.log" >> "$work/all-out.tsv" || true
done
cp "$work/all-out.tsv" "$out/attack-out.tsv"
"$work/attack_analyze" "$out/exact_reference.tsv" "$work/all-out.tsv" "$out/report.txt"
find "$out" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > "$out/SHA256SUMS"
sacct -X -j "$SLURM_JOB_ID" --format=JobID,State,Elapsed,MaxRSS,NodeList,AllocTRES -P > "$out/slurm-accounting.txt" || true
printf 'COMPLETED %s\n' "$SLURM_JOB_ID" > "$out/COMPLETED"
