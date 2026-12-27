#!/usr/bin/env bash
#SBATCH --job-name=madaros-global-barrier
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --cpus-per-task=4
#SBATCH --mem=88G
#SBATCH --time=12:00:00
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --chdir=/tmp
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

JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/madaros-global-store-barrier-${JOB}"
SOURCE="$WORK/source"
REMOTE="https://github.com/Sounio-lang/sounio.git"
BRANCH="fix/madaros-global-store-barrier-false-handle"
EXPECTED_TREE="2f256699c727ffca4e9a40de7590635ee6509d2b"

# Compute nodes do not mount the login worktree or the requested CephFS
# receipt path. Record small immutable receipts in Slurm accounting; the
# login-side handoff assembles the full CephFS receipt from these names.
rec() {
    srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="$1" true < /dev/null > /dev/null 2>&1 || true
}
fail_step() {
    rec "global-fail-$1"
    exit 2
}

mkdir -p "$WORK" || fail_step workdir
rec "global-node-$(hostname | tr -cd 'A-Za-z0-9_.-' | cut -c1-30)"

git clone --depth 1 --no-tags --branch "$BRANCH" "$REMOTE" "$SOURCE" > "$WORK/clone.log" 2>&1 \
    || fail_step clone
CLONED_COMMIT="$(git -C "$SOURCE" rev-parse HEAD)"
CLONED_TREE="$(git -C "$SOURCE" rev-parse HEAD:self-hosted)"
[[ "$CLONED_TREE" == "$EXPECTED_TREE" ]] || fail_step tree
rec "global-commit-$CLONED_COMMIT"
rec "global-tree-$CLONED_TREE"

GEN1="$WORK/madaros.gen1"
BUILD_RC=0
(cd "$SOURCE" && SOUNIO_BUILD_LOCK="$WORK/build.lock" bash scripts/ci/build_modular_madaros.sh "$GEN1" > "$WORK/gen1-build.log" 2>&1) || BUILD_RC=$?
rec "global-gen1-build-rc${BUILD_RC}"

GATE_RC=0
if [[ "$BUILD_RC" -eq 0 && -x "$GEN1" ]]; then
    (cd "$SOURCE" && SOUNIO_MADAROS_NOCACHE=1 MADAROS_BIN="$GEN1" \
        SOUNIO_MADAROS_FP_DIR="$WORK/fixed-point" \
        bash scripts/ci/madaros_fixed_point_gate.sh > "$WORK/fixed-point.log" 2>&1) || GATE_RC=$?
else
    GATE_RC=2
fi
rec "global-gate-rc${GATE_RC}"

record_artifact() {
    local label="$1" artifact="$2"
    if [[ -f "$artifact" ]]; then
        rec "global-${label}-$(sha256sum "$artifact" | cut -c1-64)"
    else
        rec "global-${label}-missing"
    fi
}
record_artifact gen1 "$GEN1"
record_artifact gen2 "$WORK/fixed-point/madaros.gen2"
record_artifact gen3 "$WORK/fixed-point/madaros.gen3"

exit "$GATE_RC"
