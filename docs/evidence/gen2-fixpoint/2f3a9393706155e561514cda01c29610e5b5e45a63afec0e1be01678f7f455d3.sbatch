#!/usr/bin/env bash
# Registered prediction for train/s35-universal at ce373a3c50899ac953a69549e25abd02fcc53705.
# Expected: fixed-point rung, rc=0, IR parity pass, gen2 == gen3, and
# into_acc_done >= 122. Falsifiers are any non-zero gate result, parity failure,
# missing generation, or a changed inputs key.
#
# The source tree is fetched by commit on the worker. The receipt is written
# only after the log and Slurm accounting have been inspected.
#
# Submit from t560 with: slurm-live sbatch <this-file>
# Results are kept under /orangefs/training/sounio/gen2-gate-s35-<job>.

#SBATCH --job-name=gen2-gate-s35
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --nodelist=gpuorangefs-5860-proxmox
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=54G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/sounio/gen2-gate-s35-%j.log

set -uo pipefail

HEAD_C="ce373a3c50899ac953a69549e25abd02fcc53705"
HEAD_TREE="545ef6073b6f539bf71214793a2a26b4a298405f"
EXPECTED_KEY="2f3a9393706155e561514cda01c29610e5b5e45a63afec0e1be01678f7f455d3"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/orangefs/training/sounio/gen2-gate-s35-${JOB}"
CA="/etc/ssl/certs/ca-certificates.crt"

mkdir -p "$WORK/home" || exit 2
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache"
ulimit -s unlimited 2>/dev/null || true
unset SOUC_BIN SOUNIO_SOUC_BIN MADAROS_BIN MADAROS_RAW_BIN SOUNIO_MADAROS_CACHE

rec() {
  srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="$1" true < /dev/null > /dev/null 2>&1 || true
}
sha() {
  [[ -s "$1" ]] && sha256sum "$1" | cut -c1-64 || echo none
}

rec "r-node-$(hostname | cut -c1-30)"
SRC="$WORK/src"
git init -q "$SRC" || exit 2
git -C "$SRC" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "$HEAD_C" || exit 2
git -C "$SRC" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD || exit 2
[[ "$(git -C "$SRC" rev-parse HEAD)" == "$HEAD_C" ]] || exit 2
[[ "$(git -C "$SRC" rev-parse HEAD:self-hosted)" == "$HEAD_TREE" ]] || exit 2

KEY="$(cd "$SRC" && bash scripts/ci/gen2_receipt_gate.sh 2>/dev/null | sed -n 's/^gen2 inputs key at HEAD: //p')"
rec "r-head-tree-${HEAD_TREE}"
rec "r-head-key-${KEY:-none}"
[[ "$KEY" == "$EXPECTED_KEY" ]] || exit 2

( cd "$SRC" && SOUNIO_BUILD_LOCK="$WORK/head.lock" bash scripts/ci/build_modular_madaros.sh "$WORK/madaros.gen1" > "$WORK/build.log" 2>&1 ) || exit 2
[[ -x "$WORK/madaros.gen1" ]] || exit 2
rec "r-head-${HEAD_C:0:10}-gen1-$(sha "$WORK/madaros.gen1")"

t0=$SECONDS
rc=0
( cd "$SRC" && srun --ntasks=1 --cpus-per-task=4 --mem=0 --job-name=s35-gen2-gate --export=ALL \
    env MADAROS_BIN="$WORK/madaros.gen1" \
        SOUNIO_MADAROS_FP_DIR="$WORK/fp" \
        SOUNIO_MADAROS_FP_MIN_INTO_ACC_DONE=122 \
        bash scripts/ci/madaros_fixed_point_gate.sh < /dev/null > "$WORK/gate.log" 2>&1 ) || rc=$?
rec "r-head-gate-rc${rc}-s$((SECONDS - t0))"
rec "r-head-gen2-$(sha "$WORK/fp/madaros.gen2")"
rec "r-head-gen3-$(sha "$WORK/fp/madaros.gen3")"
grep -m 2 -iE 'ir parity|parity' "$WORK/gate.log" | while read -r line; do
  rec "r-head-irparity-$(echo "$line" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-100)"
done
{ grep -m 12 -E 'reached|rung|FAIL|error|Error|PASS|_OK|into_acc_done|not in the layout table|^         - ' "$WORK/gate.log" || true; tail -n 5 "$WORK/gate.log"; } |
  while read -r line; do rec "r-head-log-$(echo "$line" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-100)"; done

echo "S35_GEN2_JOB=${JOB}"
echo "S35_GEN2_WORK=${WORK}"
echo "S35_GEN2_KEY=${KEY}"
echo "S35_GEN2_GATE_RC=${rc}"
echo "S35_GEN2_GEN1_SHA256=$(sha "$WORK/madaros.gen1")"
echo "S35_GEN2_GEN2_SHA256=$(sha "$WORK/fp/madaros.gen2")"
echo "S35_GEN2_GEN3_SHA256=$(sha "$WORK/fp/madaros.gen3")"
echo "--- gate tail ---"
tail -n 40 "$WORK/gate.log" 2>/dev/null || true
exit "$rc"
