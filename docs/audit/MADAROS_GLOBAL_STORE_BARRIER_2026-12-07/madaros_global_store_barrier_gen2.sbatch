#!/usr/bin/env bash
#SBATCH --job-name=madaros-global-barrier
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --cpus-per-task=4
#SBATCH --mem=88G
#SBATCH --time=12:00:00
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --chdir=/home/devsounio/.paradev/worktrees/Sounio/fix/madaros-global-store-barrier-false-handle
#SBATCH --output=/tmp/madaros-global-barrier-%j.log
#
# Prediction registered before submission, 2026-12-07:
#   The repaired self-hosted tree reaches the fixpoint rung: gen2 == gen3,
#   both compile/run steps return 0, and the fixed-point gate returns 0.
# Model: scalar i64 IrStoreGlobal sites are stamped by the typed lowerer and
# omit the barrier; reference/aggregate global sites retain the barrier. The
# scalar path adds no runtime compare; the reference path is unchanged.
# Falsifier: any witness mismatch, source check/build error, gen2 != gen3,
# or non-zero fixed-point gate status.
# Resource rule: no --nodelist; exclude dl380p and 5860 explicitly.

set -uo pipefail

ROOT="$(pwd -P)"
JOB="${SLURM_JOB_ID:-manual}"
RECEIPT_DIR="/var/lib/cephfs-slurm/training/claude/madaros-global-handle"
WORK="/scratch/madaros-global-store-barrier-${JOB}"
mkdir -p "$WORK" "$RECEIPT_DIR" || exit 2

{
    printf 'prediction=fixpoint gen2==gen3 rc=0\n'
    printf 'commit=%s\n' "$(git -C "$ROOT" rev-parse HEAD)"
    printf 'self_hosted_tree=%s\n' "$(git -C "$ROOT" rev-parse HEAD:self-hosted)"
    printf 'node=%s\n' "$(hostname)"
    printf 'job=%s\n' "$JOB"
} > "$WORK/metadata.txt"

GEN1="$WORK/madaros.gen1"
BUILD_RC=0
(cd "$ROOT" && SOUNIO_BUILD_LOCK="$WORK/build.lock" bash scripts/ci/build_modular_madaros.sh "$GEN1" > "$WORK/gen1-build.log" 2>&1) || BUILD_RC=$?
printf 'gen1_build_rc=%s\n' "$BUILD_RC" >> "$WORK/metadata.txt"

GATE_RC=0
if [[ "$BUILD_RC" -eq 0 && -x "$GEN1" ]]; then
    (cd "$ROOT" && SOUNIO_MADAROS_NOCACHE=1 MADAROS_BIN="$GEN1" \
        SOUNIO_MADAROS_FP_DIR="$WORK/fixed-point" \
        bash scripts/ci/madaros_fixed_point_gate.sh > "$WORK/fixed-point.log" 2>&1) || GATE_RC=$?
else
    GATE_RC=2
fi
printf 'fixed_point_gate_rc=%s\n' "$GATE_RC" >> "$WORK/metadata.txt"

for artifact in "$GEN1" "$WORK/fixed-point/madaros.gen2" "$WORK/fixed-point/madaros.gen3"; do
    if [[ -f "$artifact" ]]; then
        sha256sum "$artifact"
    else
        printf 'MISSING %s\n' "$artifact"
    fi
done > "$WORK/artifact-sha256.txt"

cp "$WORK/metadata.txt" "$RECEIPT_DIR/job-${JOB}.metadata.txt"
cp "$WORK/artifact-sha256.txt" "$RECEIPT_DIR/job-${JOB}.artifact-sha256.txt"
cp "$WORK/gen1-build.log" "$RECEIPT_DIR/job-${JOB}.gen1-build.log" 2>/dev/null || true
cp "$WORK/fixed-point.log" "$RECEIPT_DIR/job-${JOB}.fixed-point.log" 2>/dev/null || true

exit "$GATE_RC"
