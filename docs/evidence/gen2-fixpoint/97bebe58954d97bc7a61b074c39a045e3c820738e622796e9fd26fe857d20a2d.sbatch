#!/usr/bin/env bash
#SBATCH --job-name=gen2-gate-mol-l4
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --nodelist=gpuorangefs-r770-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-gate-mol-l4-%j.log
#
# Fixed-point gate for branch feat/molecular-l3 rebased on main 1361778d52 (#3759 + #3760):
# F2 (float mask of a tuple-returning method), E319, E319 refusal on every pass, E320, plus stdlib/molecular
# (forcefield_typed, C++ twin). Head 567debaad7. Compiler input key 97bebe58954d97bc7a61b074c39a045e3c820738e622796e9fd26fe857d20a2d,
# self-hosted tree afc9f26f2b79f520c2fcfd4dce7b0e7213f366c8 (HEAD:self-hosted).
#
# Prediction, registered before submission (2026-11-29):
#   rung fixpoint reached (gen2 == gen3), gate rc 0, gen1/gen2 IR parity passes.
#   Gate-step MaxRSS <= 1.15 x 39,484,072 K (job 31701), so it fits the R770's 60 GiB.
#   Wall about 5.5 ks on the R770 (jobs 32499, 32078, 33019 took 5,533 to 5,548 s); not a pass/fail criterion.
# Model: the delta against the first molecular gate (job 32078, c769a21f99) is the rebase over #3759/#3760
#   (E317/E318 in the struct-literal path, disjoint from the impl-collection path of E319/E320) and one boolean
#   in tb_method_sym_claim. Madaros built from this head typechecks self-hosted/compiler/main.sio with rc 0
#   and 0 E319/E320/E317/E318; the CI seed souc-stage2 typechecks lean.sio (native proof 18/0/0). So gen1
#   compiles this source without new errors and gen2 reproduces gen1 byte for byte.
# Falsifier: gen2 != gen3, gate rc != 0, OOM on 60 GiB, an E317-E320 on the compiler's own source,
#   or a build failure of gen1. An OOM is a receipt too (rerun on the R740, 512 GiB).
# Results as Slurm step names: r-head-tree-<40hex>, r-head-key-<64hex>, r-head-<c>-gen1-<64hex>,
#   r-head-gate-rc<rc>-s<sec>, r-head-gen2-<64hex>, r-head-gen3-<64hex>, r-head-irparity-..., r-head-log-...
# Submit (t560 is drained): cat this file /etc/ssl/certs/ca-certificates.crt > job.sbatch on sounio-ws; sbatch job.sbatch
set -uo pipefail
HEAD_C="567debaad7"
HEAD_FULL="567debaad7ff2961deb65556cd86ddc3ad072d8a"
HEAD_TREE="afc9f26f2b79f520c2fcfd4dce7b0e7213f366c8"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-gate-mol-l4-$JOB"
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
