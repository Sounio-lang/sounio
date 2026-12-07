#!/usr/bin/env bash
# N-21 lineage semantics — frozen prediction header.
# The source commit is filled with the pushed WIP commit before submission;
# the prediction block above the build is never edited after the first build.
# SOURCE_COMMIT: 5db8d3e07ff4d1404b1d90749c469fb8c87781da
# PREDICTION_FILE: claude/research/2026-12-07-n21-lineage-v2-prediction.md
# ESTIMATE: about 900 new Lean lines; about 15 minutes Slurm wall time.
# P1: retaining p and St.pc makes all-n erasure exact for arbitrary Phys.
# P2: every new theorem and labels_sound has only the standard axioms.
# P3: positive-truth M/L completeness is 100%; all 182 v2 rows agree.
# P4: W10 CHECKPROG remains false and is outside theorem coverage.
# P5: about 900 Lean lines and 15 minutes wall time.
#
# The prediction above is frozen. The source commit line is filled with the
# pushed WIP commit before submission; the fetched tree is checked exactly.
# The body is self-contained so the job has no worktree access.
#SBATCH --job-name=n21-lineage
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/n21-lineage/slurm-%j.out
#SBATCH --error=/orangefs/training/claude/n21-lineage/slurm-%j.err

set -euo pipefail
export LC_ALL=C
source_commit=5db8d3e07ff4d1404b1d90749c469fb8c87781da
remote=https://github.com/Sounio-lang/sounio.git
root=/orangefs/training/claude/n21-lineage
out="$root/job-$SLURM_JOB_ID"
work="/tmp/n21-lineage-$SLURM_JOB_ID"
mkdir -m 700 -p "$work/home/.cache" "$out" "$out/inputs" "$out/checkout"
export HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache"
export GIT_TERMINAL_PROMPT=0
export GIT_SSL_CAINFO="$work/ca.crt" SSL_CERT_FILE="$work/ca.crt"
exec > >(tee "$out/job.stdout") 2> >(tee "$out/job.stderr" >&2)

finish() {
  rc=$?
  trap - EXIT
  printf '%s\n' "$rc" > "$out/exit-code"
  (cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS) || true
  rm -rf -- "$work"
  exit "$rc"
}
trap finish EXIT

awk 'p { print } /^__CA_BUNDLE__$/ { p=1 }' "$0" > "$GIT_SSL_CAINFO"
grep -q 'BEGIN CERTIFICATE' "$GIT_SSL_CAINFO"
sed '/^__CA_BUNDLE__$/q' "$0" > "$out/inputs/2026-12-07-n21-lineage.sbatch"
printf 'node=%s\njob=%s\npartition=%s\nqos=%s\n' "$(hostname)" "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$SLURM_JOB_QOS" | tee "$out/allocation.txt"

git init -q "$work/repo"
git -C "$work/repo" remote add origin "$remote"
timeout 180 git -C "$work/repo" fetch --depth 1 --no-tags origin "$source_commit"
git -C "$work/repo" checkout -q -f --detach FETCH_HEAD
got=$(git -C "$work/repo" rev-parse HEAD)
printf 'HEAD=%s expected=%s\n' "$got" "$source_commit" | tee "$out/revisions.txt"
[[ "$got" == "$source_commit" ]]
git -C "$work/repo" archive HEAD formal | tar -x -C "$out/checkout"
git -C "$work/repo" show HEAD:claude/research/2026-12-07-n21-lineage-prediction.md > "$out/inputs/prediction-from-commit.md"
sha256sum "$out/inputs/prediction-from-commit.md" | tee "$out/inputs/prediction.sha256"

lean_root=/orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux
export PATH="$lean_root/bin:$PATH"
printf 'lean=%s\nlake=%s\n' "$(command -v lean)" "$(command -v lake)" | tee "$out/lean-toolchain.txt"

CHECKOUT_DIR="$out/checkout" LEAN_ROOT="$lean_root" BUILD_LOG="$out/lean-build.log" EVAL_OUT="$out" \
srun --exclusive --job-name=r-lineage-compile bash -c '
  set -euo pipefail
  d=/tmp/n21-lineage-lean-$SLURM_JOB_ID
  mkdir -m 700 -p "$d/home/.cache" "$d/formal"
  export HOME="$d/home" XDG_CACHE_HOME="$d/home/.cache"
  cp -a "$CHECKOUT_DIR/formal/." "$d/formal/"
  cd "$d/formal"
  export LEAN_PATH="$d/formal${LEAN_PATH:+:$LEAN_PATH}"
  for m in Core Step Check Safe SafeStep Labels Run LabelsSound Bytecode Asm Asm1 AsmExamples Asm1Examples Lineage LineageTest LineageAxioms; do
    "$LEAN_ROOT/bin/lean" -o "$d/formal/Sporos/$m.olean" "$d/formal/Sporos/$m.lean" >> "$BUILD_LOG" 2>&1
  done
  "$LEAN_ROOT/bin/lean" -o "$d/formal/Sporos/LineageEval.olean" "$d/formal/Sporos/LineageEval.lean" > "$EVAL_OUT/lineage-eval.tsv" 2>&1
  truth=/var/lib/cephfs-slurm/training/claude/n21-occupancy-v2-codex/job-35776/measurements.details.tsv
  if test -f "$truth"; then
    cp "$truth" "$EVAL_OUT/v2-measurements.details.tsv"
    awk -F '\t' '
      NR == FNR { if (NR > 1) old[$1 SUBSEP $2] = $3 "\t" $5; next }
      NR == 1 { next }
      { k = $1 SUBSEP $2; if (k in old) { split(old[k], x, "\t"); print $1 "\t" $2 "\t" x[1] "\t" x[2] "\t" $3 "\t" $5 "\t" (x[2] == $5 ? "AGREE" : "DIFF") } }
    ' "$EVAL_OUT/v2-measurements.details.tsv" "$EVAL_OUT/lineage-eval.tsv" > "$EVAL_OUT/lineage-v2-comparison.tsv"
  fi
  rm -rf -- "$d"
'

printf 'COMPILE_PASS\n' | tee "$out/status.txt"
exit 0
__CA_BUNDLE__

