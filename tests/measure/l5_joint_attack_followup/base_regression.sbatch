#!/usr/bin/env bash
#SBATCH --job-name=l5-attack-base
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/l5-joint-differences-fix/followup-base-%j.log
set -euo pipefail
pin=999659a453cc8f5858fb39a61d4493cd0e903ddc
old=f7d35f05f72f3a5929a8e8691df5169ce764e4d9
out=/orangefs/training/claude/l5-joint-differences-fix/followup-base-$SLURM_JOB_ID
work=/tmp/l5-joint-attack-base-$SLURM_JOB_ID
mkdir -p "$out" "$work/home" "$work/tmp"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache" LC_ALL=C
git init -q "$work/src"
cd "$work/src"
git fetch -q --depth 2 --no-tags https://github.com/Sounio-lang/sounio.git "$pin" "$old"
git -c advice.detachedHead=false checkout -q --detach "$pin"
git show "$pin:tests/run-pass/fusion_identity_attack_regressions.sio" > "$work/attack.sio"
git -c advice.detachedHead=false checkout -q --detach "$old"
cp "$work/attack.sio" tests/run-pass/fusion_identity_attack_regressions.sio
test "$(git rev-parse HEAD)" = "$old"
printf '%s\n' "$old" > "$out/solver_commit"
./bin/souc check tests/run-pass/fusion_identity_attack_regressions.sio > "$out/check.log" 2>&1
set +e
./bin/souc run tests/run-pass/fusion_identity_attack_regressions.sio > "$out/run.log" 2>&1
rc=$?
set -e
printf 'rc=%s\n' "$rc" > "$out/result"
cat "$out/run.log"
exit "$rc"
