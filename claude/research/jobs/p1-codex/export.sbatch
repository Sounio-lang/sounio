#!/usr/bin/env bash
#SBATCH --job-name=p1-codex-export
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/p1-codex/evidence/export-%j.log
# 5ba5dbccbf863466f07e24238a93e1840b8ec7c8. Prediction: every exported declaration accepted, including seed proofs.
set -euo pipefail
base=/orangefs/training/claude/p1-codex
work=/tmp/p1-export-$SLURM_JOB_ID
input=$base/evidence/${1:?build scope}
out=$base/evidence/export-$SLURM_JOB_ID
mkdir -p "$work/home" "$out"
cd "$work"
export HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache" LEAN_NUM_THREADS=1
export PATH="/orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux/bin:$PATH"
cp -a "$input/olean" lib
export LEAN_PATH="$PWD/lib"
if [[ $1 == omega_mathlib-* ]]; then
  LEAN_PATH="$LEAN_PATH:$base/src/mathlib4/.lake/build/lib/lean"
  for p in "$base"/src/mathlib4/.lake/packages/*/.lake/build/lib/lean; do LEAN_PATH="$LEAN_PATH:$p"; done
fi
(cd lib && find . -type f -name '*.olean' | sed 's|^./||;s|/|.|g;s|\.olean$||' | LC_ALL=C sort) > "$out/modules.txt"
wc -l "$out/modules.txt"
shift
driver="$base/bin/corpusExport"
if [[ ${1:-} == --group ]]; then driver="$base/bin/ownedExport"; cp "$base/evidence/$2" "$out/modules.txt"; shift 2; fi
mode=all
if [[ ${1:-} == --safe ]]; then mode=safe; shift; elif (( $# )); then mode=targets; fi
if [[ ${1:-} == X86Min.SeedA.* ]]; then echo Bootstrap.SeedA > "$out/modules.txt"; fi
if [[ ${1:-} == SporosX1.stage1_* ]]; then echo Bootstrap.SporosX1Final > "$out/modules.txt"; fi
rc=0
srun -n1 -c"$SLURM_CPUS_PER_TASK" --mem=0 -J p1-export "$base/bin/time" -f '%e %M' -o "$out/time" "$driver" "$mode" "$out/inventory.jsonl" "$out/modules.txt" "$@" > "export.ndjson" 2> "$out/export.stderr" || rc=$?
if (( rc == 0 )) && [[ -s export.ndjson ]] && ! grep -iq 'PANIC' "$out/export.stderr"; then
  mv export.ndjson "$out/export.ndjson"
  (cd "$out" && sha256sum export.ndjson > SHA256SUMS && wc -c export.ndjson > bytes)
else
  (( rc != 0 )) || rc=1
fi
echo "$rc" > "$out/rc"
rm -rf "$work"
exit "$rc"
