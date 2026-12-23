#!/usr/bin/env bash
#SBATCH --job-name=l5-focused-final
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/l5-joint-differences-fix/focused-final-%j.log
set -euo pipefail
pin=daa672c905984b3c40d9bbeceee88b250eeb3212
out=/orangefs/training/claude/l5-joint-differences-fix/focused-final-$SLURM_JOB_ID
work=/tmp/l5-focused-final-$SLURM_JOB_ID
mkdir -p "$out" "$work/home" "$work/tmp"
exec > "$out/driver.log" 2>&1
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache" LC_ALL=C
git init -q "$work/src"
cd "$work/src"
git fetch -q --depth 1000 --no-tags https://github.com/Sounio-lang/sounio.git refs/heads/fix/l5-joint-differences
git -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$pin"
printf '%s\n' "$pin" > "$out/head"
find tests/run-pass tests/stdlib -type f -name '*.sio' \( \
  -iname '*epistemic*' -o -iname '*fusion*' -o -iname '*adr034*' -o -iname '*correlat*' \
\) | sort -u > "$work/focused.list"
printf '%s\n' tests/run-pass/fusion_identity_attack_regressions.sio >> "$work/focused.list"
sort -u "$work/focused.list" -o "$work/focused.list"
filtered="$work/focused-madaros.list"
while IFS= read -r test; do
  if grep -q 'requires: lean_single' "$test"; then continue; fi
  printf '%s\n' "$test" >> "$filtered"
done < "$work/focused.list"
mv "$filtered" "$work/focused.list"
printf 'count='; wc -l < "$work/focused.list" | tee "$out/count"
./bin/souc check stdlib/epistemic/correlation.sio > "$out/check-correlation.log" 2>&1
./bin/souc check stdlib/epistemic/fusion_identity.sio > "$out/check-fusion.log" 2>&1
bash scripts/run_sio_test_suite.sh --test-list "$work/focused.list" --format junit --jobs 2 > "$out/suite.log" 2>&1
cp test-results.xml "$out/test-results.xml"
printf 'PASS\n' > "$out/status"
