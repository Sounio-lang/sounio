#!/usr/bin/env bash
#SBATCH --job-name=madaros-3864-gen2
#SBATCH --partition=cpu-hpc
#SBATCH --nodelist=dl380p-dl380p-proxmox
#SBATCH --qos=selfcompile
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:30:00
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/madaros-3864-gen2/gen2-%j.log
#
# FOUNDER EXCEPTION 2026-12-08: pin this one Gen2 job to idle dl380p.
# Do not touch serving job 34054 on dl380; no preemption is permitted.
# Worker output is /orangefs/training/claude/madaros-3864-gen2, surfaced on
# the controller as /var/lib/cephfs-slurm/training/claude/madaros-3864-gen2.
#
# PREDICTION: at commit 666191a4caec237967d1c3d3a97c49995d4e01a3, Gen2 and
# Gen3 reach a byte-identical fixed point, the gate returns rc 0, and the
# six-program IR parity check passes. Gate-step MaxRSS stays <= 1.15 times
# the Slurm 35964 reference 42456384 KiB, i.e. <= 48824842 KiB.
#
# MODEL: origin/main contains the A-35578 checker observe-path repair, so the
# prior Checker_check_call_expr/lower.sio:1876 wall should be absent. This PR's
# scalar-global fix is type-directed lowering to IR_GLOBAL_NONREF_STORE_FLAG;
# it removes the value-only global barrier without adding a generated compare,
# so self-hosted gen2 should reproduce the source compiler at the fixed point.
# Anchors: Slurm 35964 fixed-point wall 01:53:20, MaxRSS 42456384 KiB at 48G;
# Slurm 35561 wall 01:37:57, MaxRSS about 41.8 GB at 48G. Falsifiers are
# gen2 != gen3, nonzero gate rc, parity failure, missing artifacts, or RSS
# above 48824842 KiB. This hardware pin is this founder-approved exception.

pin=666191a4caec237967d1c3d3a97c49995d4e01a3
set -euo pipefail
work=/tmp/madaros-3864-gen2-$SLURM_JOB_ID
out=/orangefs/training/claude/madaros-3864-gen2/$SLURM_JOB_ID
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
