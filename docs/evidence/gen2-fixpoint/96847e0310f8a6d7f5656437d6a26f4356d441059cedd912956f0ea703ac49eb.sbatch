#!/bin/bash
#SBATCH --job-name=gen2-pr3805
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-pr3805-%j.log
#
# gen2 fixed point on PR #3805 head d9a5a62a9a (main 63751c6ee2 + 3 lines: the S3b
# specializer calls imported, check/types::type_entry_list_append made pub). Main has had
# no fixed point since #3792: the batch gen2 on a9b47176 (34104) stopped at the check rung
# with 3 E-NOT-IMPORTED (+4 E175 behind them). Self-hosted tree
# 1a5264505fb170bf9273fb7acd1f68f28b6da788, inputs key
# 1ac773ad9b5bbd10ae63e80e69ea4c1d92278c18535987bd501bbe55702e24f0.
# Placement per cluster-ops runbook: cpu-hpc, selfcompile, <= 96G, CI hosts excluded, no pin.
#
# Prediction, registered before submission (2026-12-04, PR #3805):
#   gen1 = the workspace build of the same tree (sounio-ws /tmp/e2g.gen1; sha recorded in the
#     receipt when that build finishes; the gen1 build has been reproducible across nodes, 34103/34117).
#   check rung rc 0, 0 errors (measured in the workspace on this tree: rc 0, 132 modules).
#   gen2 == gen3; gate rc 0; IR parity PASS.
#   gate MaxRSS within +3% of 39,642,116 K (34026); under the 64G limit.
# Model: the three lines change visibility only; past the check rung the tree is S3b + #3797
#   (shared stub) + #3803 (BSS skip), all inert while SOUNIO_NV2_BOUNDS_CHECK is unset (the
#   probe is still opt-in on this head), so the fixed point S3b's own job (34104) predicted holds.
#   Falsifier: any check diagnostic, gen2 != gen3, gate rc != 0, IR parity FAIL. A failure past
#   the check rung is a second S3b defect (or #3797/#3803) and is classified before any revert.
HEAD_C="d9a5a62a9a"
HEAD_FULL="d9a5a62a9a0c1d2037432642ef06b48fd3a9867e"
HEAD_TREE="1a5264505fb170bf9273fb7acd1f68f28b6da788"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-pr3805-$JOB"
CA="$WORK/ca.crt"
rec() { srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="$1" true < /dev/null > /dev/null 2>&1 || true; }
die() { rec "r-abort-$(echo "$*" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-60)"; exit 2; }
sha() { [[ -s "$1" ]] && sha256sum "$1" | cut -c1-64 || echo none; }
mkdir -p "$WORK/home" || die mkdir
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache"
awk 'f { print } /^__CA_BUNDLE__$/ { f = 1 }' "$SELF" > "$CA"
grep -q 'BEGIN CERTIFICATE' "$CA" 2>/dev/null || cp /etc/ssl/certs/ca-certificates.crt "$CA" 2>/dev/null || die "no CA"
ulimit -s unlimited 2>/dev/null || true
unset SOUC_BIN SOUNIO_SOUC_BIN MADAROS_BIN MADAROS_RAW_BIN SOUNIO_MADAROS_CACHE
arm() {
  local n="$1" c="$2" d="$WORK/$1"
  git init -q "$d" || die "init $n"
  git -C "$d" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "$c" > /dev/null 2>&1 || die "fetch $n"
  git -C "$d" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD || die "checkout $n"
  [[ "$(git -C "$d" rev-parse HEAD)" == "$c" ]] || die "HEAD $n"
  local got_tree; got_tree="$(git -C "$d" rev-parse HEAD:self-hosted)"
  [[ "$got_tree" == "$HEAD_TREE" ]] || die "tree $n"
  rec "r-$n-tree-$got_tree"
  local ik; ik="$( (cd "$d" && bash scripts/ci/gen2_receipt_gate.sh 2>/dev/null) | sed -n "s/^gen2 inputs key at HEAD: //p")"
  rec "r-$n-key-${ik:-none}"
  ( cd "$d" && SOUNIO_BUILD_LOCK="$WORK/$n.lock" bash scripts/ci/build_modular_madaros.sh "$WORK/$n.gen1" > "$WORK/$n.build.log" 2>&1 )
  [[ -x "$WORK/$n.gen1" ]] || die "build $n"
  rec "r-$n-${c:0:10}-gen1-$(sha "$WORK/$n.gen1")"
  local t0=$SECONDS rc=0
  ( cd "$d" && srun --ntasks=1 --cpus-per-task=4 --mem=0 --job-name="$n-gate" --export=ALL \
      env MADAROS_BIN="$WORK/$n.gen1" SOUNIO_MADAROS_FP_DIR="$WORK/$n.fp" SOUNIO_MADAROS_FP_MIN_INTO_ACC_DONE=122 \
      bash scripts/ci/madaros_fixed_point_gate.sh < /dev/null > "$WORK/$n.gate.log" 2>&1 ) || rc=$?
  rec "r-$n-gate-rc$rc-s$((SECONDS - t0))"
  rec "r-$n-gen2-$(sha "$WORK/$n.fp/madaros.gen2")"
  rec "r-$n-gen3-$(sha "$WORK/$n.fp/madaros.gen3")"
  grep -m 2 -iE "ir parity|parity" "$WORK/$n.gate.log" | while read -r l; do
    rec "r-$n-irparity-$(echo "$l" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-100)"; done
  { grep -m 6 -E "reached|rung|FAIL|error|Error|PASS|_OK" "$WORK/$n.gate.log"; tail -n 3 "$WORK/$n.gate.log"; } | while read -r l; do
    rec "r-$n-log-$(echo "$l" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-100)"; done
}
rec "r-node-$(hostname | cut -c1-30)"
arm head "$HEAD_FULL"
rec "r-done"
exit 0
__CA_BUNDLE__
