#!/usr/bin/env bash
#SBATCH --job-name=madaros-global-witness
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/madaros-global-witness-%j.log
#
# Frozen prediction, registered before merge and source changes:
#   New-main d24bb01ca removes the prior Checker_check_call_expr/lower.sio:1876
#   Gen2 wall; if it remains, that wall is not explained by A-35578. On the
#   new base, an unpatched source-built compiler fails the positive i64 witness
#   with exit 182, passes negated/real-handle controls, and passes the restored
#   C2 test because that test's count stays below the handle-id interval. The
#   patched source-built compiler passes all four witness cases plus both region
#   gates. This job is witness evidence, not a gen2 merge receipt.
#   Resources: cpu-hpc, QOS normal, <=2 CPUs, <=16G, no nodelist; forbidden
#   dl380p and 5860 nodes are excluded.

set -uo pipefail

JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/madaros-global-witness-${JOB}"
BASE="$WORK/base"
PATCHED="$WORK/patched"
REPORT_DIR="/var/lib/cephfs-slurm/training/claude/madaros-global-handle"
REPORT="$REPORT_DIR/witness-newbase-${JOB}.md"
REMOTE="https://github.com/Sounio-lang/sounio.git"
BRANCH="fix/madaros-global-store-barrier-false-handle"

mkdir -p "$WORK" || exit 2
mkdir -p "$REPORT_DIR" 2>/dev/null || REPORT="$WORK/witness-newbase-${JOB}.md"

log() { printf '%s\n' "$*" | tee -a "$REPORT"; }
rec() {
    srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="$1" true < /dev/null > /dev/null 2>&1 || true
}

: > "$REPORT"
log "# New-base Madaros global-store witness"
log "job=$JOB"
log "node=$(hostname)"
log "date=$(date -u +%F_%T)Z"
rec "global-node-$(hostname | tr -cd 'A-Za-z0-9_.-' | cut -c1-30)"

git clone --depth 1 --no-tags --branch main "$REMOTE" "$BASE" >"$WORK/base-clone.log" 2>&1 || exit 2
git clone --depth 1 --no-tags --branch "$BRANCH" "$REMOTE" "$PATCHED" >"$WORK/patched-clone.log" 2>&1 || exit 2
BASE_COMMIT="$(git -C "$BASE" rev-parse HEAD)"
PATCHED_COMMIT="$(git -C "$PATCHED" rev-parse HEAD)"
log "base_commit=$BASE_COMMIT"
log "patched_commit=$PATCHED_COMMIT"
rec "global-base-commit-${BASE_COMMIT:0:12}"
rec "global-patched-commit-${PATCHED_COMMIT:0:12}"

export SOUNIO_MADAROS_NOCACHE=1

BASE_RAW="$WORK/madaros-base"
PATCHED_RAW="$WORK/madaros-patched"
set +e
(cd "$BASE" && SOUNIO_BUILD_LOCK="$WORK/base-build.lock" bash scripts/ci/build_modular_madaros.sh "$BASE_RAW") >"$WORK/base-build.log" 2>&1
base_build_rc=$?
(cd "$PATCHED" && SOUNIO_BUILD_LOCK="$WORK/patched-build.lock" bash scripts/ci/build_modular_madaros.sh "$PATCHED_RAW") >"$WORK/patched-build.log" 2>&1
patched_build_rc=$?
set -e
log "base_build_rc=$base_build_rc"
log "patched_build_rc=$patched_build_rc"
rec "global-base-build-rc${base_build_rc}"
rec "global-patched-build-rc${patched_build_rc}"
if [[ "$base_build_rc" -ne 0 || "$patched_build_rc" -ne 0 ]]; then
    tail -40 "$WORK/base-build.log" >>"$REPORT"
    tail -40 "$WORK/patched-build.log" >>"$REPORT"
    sha256sum "$BASE_RAW" "$PATCHED_RAW" 2>/dev/null >>"$REPORT" || true
    exit 1
fi
sha256sum "$BASE_RAW" "$PATCHED_RAW" >>"$REPORT"
rec "global-base-raw-$(sha256sum "$BASE_RAW" | cut -c1-64)"
rec "global-patched-raw-$(sha256sum "$PATCHED_RAW" | cut -c1-64)"

RP="$PATCHED/tests/run-pass"
run_case() {
    local driver="$1" raw="$2" src="$3" label="$4" want_rc="$5" want_text="$6"
    local elf="$WORK/${label}.elf" out="$WORK/${label}.out" build_rc run_rc
    set +e
    (ulimit -s 524288 2>/dev/null || true; SOUNIO_STDLIB_PATH="$PATCHED/stdlib" MADAROS_RAW_BIN="$raw" "$driver" build "$src" -o "$elf") >"$WORK/${label}.build.log" 2>&1
    build_rc=$?
    if [[ "$build_rc" -eq 0 ]]; then
        timeout 300 "$elf" >"$out" 2>&1
        run_rc=$?
    else
        run_rc=125
    fi
    set -e
    if [[ "$run_rc" -eq "$want_rc" ]] && grep -qF "$want_text" "$out" 2>/dev/null; then
        log "case=$label build_rc=$build_rc run_rc=$run_rc verdict=PASS"
        rec "global-${label}-rc${run_rc}"
        return 0
    fi
    log "case=$label build_rc=$build_rc run_rc=$run_rc verdict=FAIL expected_rc=$want_rc expected_text=$want_text"
    rec "global-${label}-fail-rc${run_rc}"
    tail -40 "$WORK/${label}.build.log" >>"$REPORT" 2>/dev/null || true
    tail -40 "$out" >>"$REPORT" 2>/dev/null || true
    return 1
}

baseline_cases_rc=0
run_case "$BASE/bin/madaros" "$BASE_RAW" "$RP/madaros_global_i64_store_barrier_positive.sio" baseline-positive 182 "madaros: handles full" || baseline_cases_rc=1
run_case "$BASE/bin/madaros" "$BASE_RAW" "$RP/madaros_global_i64_store_barrier_negated.sio" baseline-negated 0 "MADAROS_GLOBAL_I64_NEGATED PASS" || baseline_cases_rc=1
run_case "$BASE/bin/madaros" "$BASE_RAW" "$RP/madaros_global_real_handle_store_barrier.sio" baseline-real-handle 0 "MADAROS_GLOBAL_REAL_HANDLE PASS" || baseline_cases_rc=1
run_case "$BASE/bin/madaros" "$BASE_RAW" "$RP/slh_dsa_sha2_128s_c2.sio" baseline-slh-c2 0 "SLH_DSA_SHA2_128S_C2_SELFTEST PASS" || baseline_cases_rc=1
log "baseline_cases_rc=$baseline_cases_rc"
rec "global-baseline-cases-rc${baseline_cases_rc}"

set +e
(cd "$PATCHED" && SOUNIO_STDLIB_PATH="$PATCHED/stdlib" MADAROS_RAW_BIN="$PATCHED_RAW" bash scripts/ci/madaros_global_store_barrier_gate.sh) >"$WORK/patched-witness-gate.log" 2>&1
patched_witness_rc=$?
(cd "$PATCHED" && SOUNIO_STDLIB_PATH="$PATCHED/stdlib" MADAROS_RAW_BIN="$PATCHED_RAW" bash scripts/ci/madaros_region_reclaim_gate.sh) >"$WORK/patched-region-gate.log" 2>&1
patched_region_rc=$?
(cd "$PATCHED" && SOUNIO_STDLIB_PATH="$PATCHED/stdlib" MADAROS_RAW_BIN="$PATCHED_RAW" bash scripts/ci/madaros_loop_region_gate.sh) >"$WORK/patched-loop-gate.log" 2>&1
patched_loop_rc=$?
set -e
log "patched_witness_rc=$patched_witness_rc"
log "patched_region_rc=$patched_region_rc"
log "patched_loop_rc=$patched_loop_rc"
rec "global-patched-witness-rc${patched_witness_rc}"
rec "global-patched-region-rc${patched_region_rc}"
rec "global-patched-loop-rc${patched_loop_rc}"
for f in patched-witness-gate patched-region-gate patched-loop-gate; do
    log "## $f"
    tail -80 "$WORK/$f.log" >>"$REPORT"
done

log "## artifact hashes"
sha256sum \
    "$PATCHED/stdlib/crypto/slh_dsa_sha2_128s.sio" \
    "$PATCHED/tests/run-pass/slh_dsa_sha2_128s_c2.sio" \
    "$PATCHED/tests/run-pass/madaros_global_i64_store_barrier_positive.sio" \
    "$PATCHED/tests/run-pass/madaros_global_i64_store_barrier_negated.sio" \
    "$PATCHED/tests/run-pass/madaros_global_real_handle_store_barrier.sio" \
    "$PATCHED/scripts/ci/madaros_global_store_barrier_gate.sh" \
    "$PATCHED/scripts/ci/madaros_region_reclaim_gate.sh" \
    "$PATCHED/scripts/ci/madaros_loop_region_gate.sh" >>"$REPORT"

if [[ "$baseline_cases_rc" -eq 0 && "$patched_witness_rc" -eq 0 && "$patched_region_rc" -eq 0 && "$patched_loop_rc" -eq 0 ]]; then
    log "VERDICT=PASS"
    rec "global-verdict-pass"
    exit 0
fi
log "VERDICT=FAIL"
rec "global-verdict-fail"
exit 1
