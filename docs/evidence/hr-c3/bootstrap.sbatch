#!/bin/bash
#SBATCH --job-name=hr-c3-gen2
#SBATCH --partition=cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --cpus-per-task=4
#SBATCH --mem=56G
#SBATCH --time=04:00:00
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --nodelist=gpuorangefs-5860-proxmox
#SBATCH --output=/orangefs/training/hr-c3-20261221/bootstrap-%j.log
set -eo pipefail
root=/orangefs/training/hr-c3-20261221
out="$root/$SLURM_JOB_ID"
mkdir "$out"
work=$(mktemp -d /tmp/hr-c3.XXXXXXXX)
mkdir -p "$work"/{home,tmp,cache,fp}
save() {
 rc=$?
 trap - EXIT
 cp -r "$work/fp" "$out/" || exit 2
 rm -rf "$work"
 exit "$rc"
}
trap save EXIT
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache" LC_ALL=C
export SOUNIO_BUILD_LOCK="$work/build.lock" SOUNIO_MADAROS_NOCACHE=1 SOUNIO_MADAROS_CACHE="$work/cache" MADAROS_VMEM_LIMIT_KB=unlimited
git init -q "$work/src"
cd "$work/src"
pin=75c4083228db5ffa4a37b34c822bac7ff669074b
cp "$root/source.pack" "$work/source.pack"
echo "4bc862d3b13c2d5c24973f9fbcce870fc9a4b4aa8023b1bf198f0945017e6c1b  $work/source.pack" | sha256sum -c -
echo "$pin" > .git/shallow
git index-pack --stdin < "$work/source.pack"
git -c advice.detachedHead=false checkout -q --detach "$pin"
test -z "$(git status --porcelain)"
git rev-parse HEAD HEAD^{tree} > "$out/identity"
test "$(git rev-parse HEAD)" = "$pin"
test "$(git rev-parse HEAD^{tree})" = 62477ad3a7e67ad93c423e93e8b6271844383839
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
ulimit -Ss 1048576
bash scripts/ci/gen2_receipt_gate.sh --pending-ok > "$out/inputs"
grep -Fx 'gen2 inputs key at HEAD: 8327ef84506046135b796a189de1480169901c6372851db4d9c5c2ba73e7aa0b' "$out/inputs"
sha256sum bin/souc-{linux-x86_64,lean-single-x86_64} > "$out/seeds"
bash scripts/ci/build_modular_madaros.sh "$work/gen1" > "$out/build.log" 2>&1
chmod +x "$work/gen1"
export MADAROS_BIN="$work/gen1"
for top in accumulator counter; do
 "$MADAROS_BIN" compile examples/fpga/hr102_$top.sio -t fpga-u250 -o "$out/$top.cpp" > "$out/$top.log" 2>&1
 grep SIO_FPGA_PERSISTENT_V1_OK "$out/$top.log"
done
sed 's/^@persistent$/@persistent\n@persistent/' examples/fpga/hr102_counter.sio > "$work/bad.sio"
if "$MADAROS_BIN" compile "$work/bad.sio" -t fpga-u250 -o "$work/bad.cpp" > "$out/bad.log" 2>&1; then exit 3; fi
test ! -s "$work/bad.cpp"
cp "$work/gen1" "$out/gen1"
sha256sum "$work/gen1" > "$out/gen1.sha256"
export SOUNIO_MADAROS_FP_DIR="$work/fp" SOUNIO_MADAROS_FP_EXPECT=fixpoint SOUNIO_MADAROS_FP_MIN_INTO_ACC_DONE=122 SOUNIO_MADAROS_FP_SRC=self-hosted/compiler/main.sio
start=$(date +%s)
bash scripts/ci/madaros_fixed_point_gate.sh > "$out/gate.log" 2>&1
echo $(($(date +%s)-start)) > "$out/wall_s"
grep -F 'MADAROS_FIXED_POINT_OK:' "$out/gate.log"
grep -F '[madaros-ir-parity] PASS' "$work/fp/ir_parity.log"
cmp "$work/fp/madaros.gen2" "$work/fp/madaros.gen3"
bash scripts/ci/madaros_gen1_gen2_ir_parity_gate.sh "$work/gen1" "$work/fp/madaros.gen2" > "$out/parity.log" 2>&1
grep -F '[madaros-ir-parity] PASS' "$out/parity.log"
sha256sum "$work/fp"/madaros.gen{2,3} > "$out/fixed-point.sha256"
date -u +%F > "$out/date"
