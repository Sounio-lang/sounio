#!/usr/bin/env bash
#SBATCH --job-name=p1-codex-omega
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/p1-codex/evidence/omega-%j.log
# Corpus 5ba5dbccbf863466f07e24238a93e1840b8ec7c8. Predict three-kernel agreement and <=96 GiB.
# Explicit compatibility experiment with Mathlib v4.33.0, db584cd6d46c92f209a44c0f1c829460d327499d.
set -euo pipefail
base=/orangefs/training/claude/p1-codex
work=/tmp/p1-omega-$SLURM_JOB_ID
out=$base/evidence/omega_mathlib-$SLURM_JOB_ID
mkdir -p "$work/home" "$out/olean/OmegaMathlib"
export HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache" LEAN_NUM_THREADS=2
cd "$work"
tar xf "$base/corpus.tar"
tc=/orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux
export PATH="$tc/bin:$PATH"
cd formal/omega_mathlib
mkdir -p lib/OmegaMathlib
export LEAN_PATH="$PWD/lib:$base/src/mathlib4/.lake/build/lib/lean"
for p in "$base"/src/mathlib4/.lake/packages/*/.lake/build/lib/lean; do LEAN_PATH="$LEAN_PATH:$p"; done
worst=0
for m in EpistemicPower AccumulatorBounds InternedChemicalGraph EpistemicMapBound GlycolysisEpistemic EpistemicArena; do
  rc=0
  srun -n1 -c2 --mem=0 -J "build-$m" lean -o "lib/OmegaMathlib/$m.olean" "OmegaMathlib/$m.lean" > "$out/$m.log" 2>&1 || rc=$?
  echo -e "OmegaMathlib.$m\t$rc" >> "$out/build.tsv"
  (( rc <= worst )) || worst=$rc
done
cp -a lib/. "$out/olean/"
echo "$worst" > "$out/rc"
rm -rf "$work"
exit "$worst"
