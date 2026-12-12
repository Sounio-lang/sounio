#!/usr/bin/env bash
#SBATCH --job-name=train-gen2
#SBATCH --partition=cpu-hpc
#SBATCH --constraint=dl380
#SBATCH --qos=selfcompile
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox,gpuorangefs-r770-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:30:00
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/train/integrator/gen2-%j.log
# PREDICTION: Gen2 == gen3, all six IR witnesses match, minimum 122 accumulated functions, and the fixed point reaches completion. Divergence, refusal, or a resource limit falsifies this prediction.
pin=b39bd8ee58b13ec113c2a62bbfd6cec7f1a3a91e
set -euo pipefail
work=/tmp/train-gen2-$SLURM_JOB_ID
out=/orangefs/training/claude/train/integrator/$SLURM_JOB_ID
mkdir -p "$work"/{home,tmp} "$out"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache" LC_ALL=C
awk 'f{print} /^__CA_BUNDLE__$/{f=1}' "$0" > "$work/ca.crt"
grep -q 'BEGIN CERTIFICATE' "$work/ca.crt"
git init -q "$work/src"
cd "$work/src"
git -c http.sslCAInfo="$work/ca.crt" fetch -q --depth 1 --no-tags https://github.com/Sounio-lang/sounio.git "$pin"
git -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$pin"
printf '%s\n' "$pin" > "$out/head"
ulimit -s 1048576
export SOUNIO_STDLIB_PATH="$PWD/stdlib" out work pin
step() { local n=$1; shift; srun -N1 -n1 -c "${SLURM_CPUS_PER_TASK}" --chdir="$PWD" --mem=0 --job-name="r-$n" "$@" </dev/null; }
# Rebuild on the fetched inputs even if an unrelated job produced an ELF.
export SOUNIO_BUILD_LOCK="$work/build.lock" SOUNIO_MADAROS_NOCACHE=1
export SOUNIO_MADAROS_CACHE="$work/cache"
bash scripts/ci/gen2_receipt_gate.sh --pending-ok > "$out/input.log"
key=$(awk '/^gen2 inputs key at HEAD:/ {print $NF}' "$out/input.log")
test -n "$key"
step build-gen1 bash scripts/ci/build_modular_madaros.sh "$work/gen1" > "$work/build.log" 2>&1 || { tail -80 "$work/build.log" > "$out/build-error"; exit 1; }
tail -30 "$work/build.log" > "$out/build-tail"
export SOUNIO_MADAROS_FP_DIR="$work/fp" SOUNIO_MADAROS_FP_EXPECT=fixpoint SOUNIO_MADAROS_FP_MIN_INTO_ACC_DONE=122 MADAROS_BIN="$work/gen1"
save(){ local rc=$?; trap - EXIT; for f in check gen2 gen3 ir_parity; do if test -f "$work/fp/$f.log"; then tail -120 "$work/fp/$f.log" > "$out/$f-tail"; fi; done; exit "$rc"; }
trap save EXIT
sha256sum "$work/gen1" > "$out/gen1.sha256"
step fixed-point bash scripts/ci/madaros_fixed_point_gate.sh > "$out/gate.log" 2>&1
grep -F 'gen2 == gen3' "$out/gate.log"
grep -F '[madaros-ir-parity] PASS: gen1 and gen2 lower 6 programs to identical IR' "$work/fp/ir_parity.log"
cmp "$work/fp/madaros.gen2" "$work/fp/madaros.gen3"
sha256sum "$work/fp"/madaros.gen{2,3} > "$out/fixed-point.sha256"
date -u +%F > "$out/date"
printf '%s\n' "$key" > "$out/passed-key"
step receipt-pass true

exit 0
__CA_BUNDLE__
