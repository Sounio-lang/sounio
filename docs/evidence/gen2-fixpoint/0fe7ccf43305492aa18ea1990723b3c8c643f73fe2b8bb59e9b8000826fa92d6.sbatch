#!/usr/bin/env bash
#SBATCH --job-name=gen2-gate-implpriv
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --nodelist=gpuorangefs-r770-proxmox
#SBATCH --cpus-per-task=4
#SBATCH --mem=54G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-gate-implpriv-%j.log
#
# Fixed-point gate for branch fix/check-impl-private-field at 432cbe7d5a = main fe11b1aee7 + one checker
# change: checker_field_visible_inplace grants the impl-name private-field privilege only inside the
# struct's defining module (self-hosted/check/check.sio), + a compile-fail test + a changelog fragment.
# Compiler input key 0fe7ccf43305492aa18ea1990723b3c8c643f73fe2b8bb59e9b8000826fa92d6 (gen2_receipt_gate.sh),
# self-hosted tree 443629eb85ca76f3291a5f2789b5f4b7e837c93c.
#
# Prediction, registered before submission (2026-11-30 ~14:4x UTC):
#   rung fixpoint, gen2 == gen3, rc 0, IR parity PASS (6 programs); gate MaxRSS within 1% of 39,495,628 K.
#   gen1 != 36f1c265... and gen2 != 0c1a991b... (the compiler source changed: one condition added).
# Model: `madaros check self-hosted/compiler/main.sio` with the patched compiler already gave 0 errors
#   (C2), so no private field of the compiler is reached through a cross-module impl; the change adds one
#   conjunct to a boolean, which lowers to new code but cannot change what the compiler emits for itself
#   beyond its own text.
# Falsifier: gen2 != gen3, rc != 0, a check error on main.sio, IR parity FAIL, OOM.
# Results as Slurm step names: r-head-tree-, r-head-key-, r-head-<c>-gen1-, r-head-gate-rc, r-head-gen2-, r-head-gen3-, ...
set -uo pipefail
HEAD_C="432cbe7d5a"
HEAD_FULL="432cbe7d5a52a004b9c1a9c33a47fb896717607d"
HEAD_TREE="443629eb85ca76f3291a5f2789b5f4b7e837c93c"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-gate-implpriv-$JOB"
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
