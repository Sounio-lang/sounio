#!/usr/bin/env bash
#SBATCH --job-name=pharos-live-gen2
#SBATCH --partition=cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/pharos-live-gen2/gen2-%j.log
#
# Gen2 fixed-point receipt job for the Pharos Live loss ledger
# (feat/pharos-live-loss-ledger, stacked on PR #4170). The branch changes
# self-hosted/ (the ledger core, its call sites in the optimiser, lowering,
# front end and code generation, and two miscompile fixes), so its head needs
# its own receipt at docs/evidence/gen2-fixpoint/.
#
# The commit is read from a shallow bare clone on the shared filesystem, not
# from GitHub: the branch was not pushed when the job was submitted. The submit
# script (claude/research/pharos-live-gen2-submit.sh) writes that clone next to
# the log. It holds the real commit object, so HEAD here is the pin itself. The
# receipt names the commit; the receipt gate can verify it once that commit is
# on origin.
#
# PREDICTION (written before submission): at pin @COMMIT@, gen2 == gen3
# byte-identical, gate rc 0, IR parity pass. Model: every ledger call returns at
# its first line when recording is off, and the fixed-point gate does not pass
# --emit-loss-ledger or --max-loss, so the compiler's own compilation takes the
# same route as before; measured on this tree, 32 of 32 user-program ELFs are
# byte-identical to a main-built compiler's with no ledger flag. The two fixes
# (parse-time fold of module-level initialisers, f64 alias classification)
# change what the compiler emits for programs that use those constructs; the
# compiler's own source could be such a program, and that is the part of this
# prediction held with less confidence. Falsifiers: gen2 != gen3, nonzero rc,
# parity failure, missing artifacts.
# Anchors: receipt da3a20b3 wall 4693 s, MaxRSS 33 GiB; Slurm 35964 wall
# 01:53:20, MaxRSS 42456384 KiB.
# An earlier run of this job, Slurm 65416 at e699b692d4, was submitted before an
# independent review changed the compiler; its result is evidence for that
# commit only. This file is resubmitted for the reviewed head.

pin=@COMMIT@
set -euo pipefail
work=/tmp/pharos-live-gen2-$SLURM_JOB_ID
share=/orangefs/training/claude/pharos-live-gen2
out=$share/$SLURM_JOB_ID
srcrepo=$share/src-$pin.git
mkdir -p "$work"/{home,tmp} "$out"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache" LC_ALL=C
test -d "$srcrepo"
git init -q "$work/src"
cd "$work/src"
git fetch -q --depth 1 --no-tags "file://$srcrepo" refs/heads/pin
git -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$pin"
printf '%s\n' "$pin" > "$out/head"
git rev-parse 'HEAD^{tree}' > "$out/tree"
ulimit -s 1048576
export SOUNIO_STDLIB_PATH="$PWD/stdlib" out work pin
step() { local n=$1; shift; srun -N1 -n1 -c "${SLURM_CPUS_PER_TASK}" --chdir="$PWD" --mem=0 --job-name="r-$n" "$@" </dev/null; }
export SOUNIO_BUILD_LOCK="$work/build.lock" SOUNIO_MADAROS_NOCACHE=1
export SOUNIO_MADAROS_CACHE="$work/cache"
bash scripts/ci/gen2_receipt_gate.sh --pending-ok > "$out/input.log"
key=$(awk '/^gen2 inputs key at HEAD:/ {print $NF}' "$out/input.log")
test -n "$key"
step build-gen1 bash scripts/ci/build_modular_madaros.sh "$work/gen1" > "$work/build.log" 2>&1 || { tail -80 "$work/build.log" > "$out/build-error"; exit 1; }
tail -30 "$work/build.log" > "$out/build-tail"
export SOUNIO_MADAROS_FP_DIR="$work/fp" SOUNIO_MADAROS_FP_EXPECT=fixpoint SOUNIO_MADAROS_FP_MIN_INTO_ACC_DONE=122 MADAROS_BIN="$work/gen1"
save(){ local rc=$?; trap - EXIT; for f in check gen2 gen3 ir_parity; do if test -f "$work/fp/$f.log"; then tail -120 "$work/fp/$f.log" > "$out/$f-tail"; fi; done; exit "$rc"; }
trap save EXIT
sha256sum "$work/gen1" > "$out/gen1.sha256"
step fixed-point bash scripts/ci/madaros_fixed_point_gate.sh > "$out/gate.log" 2>&1
grep -F 'gen2 == gen3' "$out/gate.log"
grep -F '[madaros-ir-parity] PASS: gen1 and gen2 lower 6 programs to identical IR' "$work/fp/ir_parity.log"
cmp "$work/fp/madaros.gen2" "$work/fp/madaros.gen3"
sha256sum "$work/fp"/madaros.gen{2,3} > "$out/fixed-point.sha256"
date -u +%F > "$out/date"
printf '%s\n' "$key" > "$out/passed-key"
step receipt-pass true

exit 0
