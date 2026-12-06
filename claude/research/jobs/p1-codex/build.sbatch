#!/usr/bin/env bash
#SBATCH --job-name=p1-codex-build
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --chdir=/tmp
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/p1-codex/evidence/build-%j.log
# Corpus 5ba5dbccbf863466f07e24238a93e1840b8ec7c8
# Prediction: complete three-kernel agreement, seed-heavy elaboration, <=96 GiB per check.
set -euo pipefail
pkg=${1:?formal|lean4|omega_mathlib}
base=/orangefs/training/claude/p1-codex
work=/tmp/p1-build-$SLURM_JOB_ID
out=$base/evidence/$pkg-$SLURM_JOB_ID
mkdir -p "$work/home" "$out"
export HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache" LEAN_NUM_THREADS=4
cd "$work"
echo '96e4dde3bd7ee0db3cc89cd4c349ba79403c645148d91cf59c39f614586735a0  corpus.tar' | (cd "$base" && sha256sum -c -)
tar xf "$base/corpus.tar"
cp -a /orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux "$work/lean"
export PATH="$work/lean/bin:$PATH"
lean --version
if [[ $pkg == formal ]]; then cd formal; else cd "formal/$pkg"; fi
if [[ $pkg == omega_mathlib ]]; then
  mkdir -p .lake
  tar xf "$base/mathlib-deps.tar" -C .lake
  cp "$base/omega-manifest.json" lake-manifest.json
fi
sed -nE 's/^lean_lib «?([^ »]+)»? where.*/\1/p' lakefile.lean > "$out/targets.txt"
if (( $# > 1 )); then shift; printf "%s\n" "$@" > "$out/targets.txt"; fi
worst=0
while read -r target; do
  printf 'start %s %s\n' "$(date -u +%T)" "$target"
  rc=0
  srun -n1 -c"$SLURM_CPUS_PER_TASK" --mem=0 -J "build-$target" lake build "$target" < /dev/null > "$out/$target.log" 2>&1 || rc=$?
  printf '%s\t%s\n' "$target" "$rc" >> "$out/build.tsv"
  (( rc <= worst )) || worst=$rc
  # Preserve completed modules after each library, including a partially failed target.
  if [[ -d .lake/build/lib/lean ]]; then
    mkdir -p "$out/olean"
    cp -ru .lake/build/lib/lean/. "$out/olean/"
  fi
done < "$out/targets.txt"
echo "$worst" > "$out/rc"
rm -rf "$work"
exit "$worst"
