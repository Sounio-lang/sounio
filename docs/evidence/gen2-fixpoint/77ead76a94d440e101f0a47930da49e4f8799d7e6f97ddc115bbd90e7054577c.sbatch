#!/bin/bash
#SBATCH --job-name=gen2-cj-s1
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --qos=selfcompile
#SBATCH --nodelist=gpuorangefs-r770-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=54G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-cj-s1-%j.log
#
# gen2 fixed point for the certified judgement S1 (S1a Decide effect + E321; S1b decide block, Judgement,
# E322/E323, kernel module identity fix): branch feat/certified-judgement-s1 head
# 625617d8e1497b70df0978cfb5ca1e6558f239b1 (5732e46a16 + merge of main 8ed3f40582). Self-hosted tree
# 8fd2a6967c9721572116e887514a88ef889819b4, inputs key 77ead76a94d440e101f0a47930da49e4f8799d7e6f97ddc115bbd90e7054577c.
# Replaces 34132 (S1a only), cancelled to pay one gen2 for both slices.
#
# Prediction, registered before submission (2026-12-04 ~20:20 UTC):
#   gen1 = 679807208f09baf6311577a4f865983f0740c39d4ae13153cee0e3281c536112 (139,803,728 B: local build of
#     this tree in the chat workspace, same build script).
#   check rung rc 0, 0 errors: the compiler sources declare no Decide, no decide block, no __sounio_decide.
#   gen2 == gen3; gate rc 0; IR parity PASS.
#   gen2 size within 187.60..187.75 MB (main 187,638,216 B; S1 adds parser and checker rules, a few KB).
#   gate MaxRSS within +5 % of 40,590,616 K (34119).
# Model: S1 rules key on effect id 30, the decide mark and the kernel name, none present in the compiler.
# Falsifier: any E321/E322/E323 at the check rung, gen2 != gen3, rc != 0, size outside the band.
HEAD_FULL="625617d8e1497b70df0978cfb5ca1e6558f239b1"
HEAD_TREE="8fd2a6967c9721572116e887514a88ef889819b4"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-cj-s1-$JOB"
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
  rec "r-$n-gen2size-$(stat -c %s "$WORK/$n.fp/madaros.gen2" 2>/dev/null || echo none)"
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
