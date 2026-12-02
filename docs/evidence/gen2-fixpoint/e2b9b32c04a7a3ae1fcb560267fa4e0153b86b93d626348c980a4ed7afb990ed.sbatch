#!/usr/bin/env bash
#SBATCH --job-name=gen2-gate-row16i
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/gen2-gate-row16i-%j.log
#
# Fixed-point gate (scripts/ci/madaros_fixed_point_gate.sh) for
# fix/global-homonym-pub-imported @ 9c3b95bcfb: #3773 (row 16 + review rounds 1-5,
# compiler at 954f2366b2) + c1ae4deb98 (grow the IR function table before the
# builtin-stub append; ir_fn_set latches writes into an ungrown chunk) + main
# 7b6fa39384 (#3769) merged in. self-hosted/ tree
# b7b9118366024af011ea60cb513fa6b2492aa6e8, inputs key
# e2b9b32c04a7a3ae1fcb560267fa4e0153b86b93d626348c980a4ed7afb990ed.
# Replaces 33944 (key b00ff080, gen2 SIGILL; diagnosis
# claude/research/2026-12-01-pr3773-gen2-sigill-diagnosis-part2.md).
#
# Prediction, registered before submission (2026-12-01 ~06:55 UTC):
#  rung fixpoint (gen2 == gen3), gate rc 0, gen1/gen2 IR parity passes;
#  gen2.log has 0 `NATIVE_REFUSAL kind=empty_stub_ud2` lines and no
#  function-table violation; gate-step MaxRSS <= 1.15 x 39,432,868 K.
# Model: 33990/33992 traced the SIGILL to the builtin `str_slice.3` stub appended
# at fn 12800 into an ungrown table chunk (dropped write, 42 nameless slots, ud2).
# With the table grown before the append, the stub keeps its name at 12800 and
# str_slice binds to it exactly as on main (stub at 12787). Nothing else in the
# PR changes Madaros's own symbol bindings (33949: identical rename sets).
# If the gate fails with an IR function-table violation, another append site
# still writes an ungrown chunk (now loud instead of silent): a NEW finding, logged.
set -uo pipefail
HEAD_C="9c3b95bcfb93b191f39f614a63767fa6a7cfe965"
HEAD_TREE="b7b9118366024af011ea60cb513fa6b2492aa6e8"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/gen2-gate-row16i-$JOB"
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
