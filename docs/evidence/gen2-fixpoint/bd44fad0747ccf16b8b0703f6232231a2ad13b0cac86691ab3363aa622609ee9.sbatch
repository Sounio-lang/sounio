#!/usr/bin/env bash
#SBATCH --job-name=gen2-gate-row16k
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-gate-row16k-%j.log
#
# Fixed-point gate for fix/global-homonym-pub-imported @ ae0058f31e = 04d5f48b73 (gen2
# 34011, cancelled when this superseded it) + one pfi change: the pub phase spells
# every load of a module (same module path) with the suffix of its first load
# (pfi_pc_canon), so one module loaded twice keeps one slot for a pub global even
# beside an unrelated homonym (Copilot r4756179175). self-hosted/ tree
# 542d44e99f6e207dceb313bc02a8250fc348d2e9,
# inputs key bd44fad0747ccf16b8b0703f6232231a2ad13b0cac86691ab3363aa622609ee9.
#
# Prediction, registered before submission (2026-12-01 ~15:30 UTC): rung fixpoint,
# gate rc 0, IR parity PASS, 0 empty_stub_ud2, merged IR 12806 functions (33995s
# 12801 + pfi_module_path_eq + pfi_pc_defines_global, pfi_pc_canon, pfi_spell_of,
# pfi_spell_tgt), gate-step MaxRSS <= 1.15 x 39,609,468 K.
# Model: Madaros loads no module twice and has no public global homonyms, so the
# canonical spelling equals the old one for every Madaros symbol; the only change
# is five more functions, inside chunk 25 (12806 < 13312).
set -uo pipefail
HEAD_C="ae0058f31e75f579a397fa4e827fcafd0e879535"
HEAD_TREE="542d44e99f6e207dceb313bc02a8250fc348d2e9"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-gate-row16k-$JOB"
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
arm() {  # arm <name> <commit> <tree>
  local n="$1" c="$2" tr="$3" d="$WORK/$1"
  git init -q "$d" || die "init $n"
  git -C "$d" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "$c" > /dev/null 2>&1 || die "fetch $n"
  git -C "$d" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD || die "checkout $n"
  [[ "$(git -C "$d" rev-parse HEAD)" == "$c" ]] || die "HEAD $n"
  local got_tree; got_tree="$(git -C "$d" rev-parse HEAD:self-hosted)"
  rec "r-$n-tree-$got_tree"
  local ik; ik="$( (cd "$d" && bash scripts/ci/gen2_receipt_gate.sh 2>/dev/null) | sed -n "s/^gen2 inputs key at HEAD: //p")"
  rec "r-$n-key-${ik:-none}"
  [[ "$got_tree" == "$tr" ]] || die "tree $n"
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
arm head "$HEAD_C" "$HEAD_TREE"
G="$WORK/head.fp/gen2.log"
rec "r-head-stubs-$(grep -c 'kind=empty_stub_ud2' "$G" 2>/dev/null || echo nolog)"
rec "r-head-fnviol-$(grep -c 'function table\|fn_table\|function-table' "$G" 2>/dev/null || echo nolog)"
grep -m2 'Merged IR' "$G" 2>/dev/null | while read -r l; do rec "r-head-merged-$(echo "$l" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-80)"; done

rec "r-done"
exit 0
__CA_BUNDLE__
