#!/bin/bash
#SBATCH --job-name=hr-c8-gen2
#SBATCH --partition=cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --cpus-per-task=4
#SBATCH --mem=56G
#SBATCH --time=04:00:00
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --nodelist=gpuorangefs-5860-proxmox
#SBATCH --output=/orangefs/training/hr-c8-20261222/final/bootstrap-%j.log
set -eo pipefail
root=/orangefs/training/hr-c8-20261222/final
out="$root/$SLURM_JOB_ID"
mkdir "$out"
work=$(mktemp -d /tmp/hr-c8.XXXXXXXX)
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
pin=6764c63844bfa1880afeeac4a3dce9243ae819de
cp "$root/source.pack" "$work/source.pack"
echo "bae66076da2eb44a263d59b21f5e6df21ec6677cb7c33bc12d4ba3f42edb325c  $work/source.pack" | sha256sum -c -
echo "$pin" > .git/shallow
git index-pack --stdin < "$work/source.pack"
git -c advice.detachedHead=false checkout -q --detach "$pin"
test -z "$(git status --porcelain)"
git rev-parse HEAD HEAD^{tree} > "$out/identity"
test "$(git rev-parse HEAD)" = "$pin"
test "$(git rev-parse HEAD^{tree})" = c7acf17fa96036bc31a6ddedfd491137311542f5
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
ulimit -Ss 1048576
bash scripts/ci/gen2_receipt_gate.sh --pending-ok > "$out/inputs"
grep -Fx 'gen2 inputs key at HEAD: 268a1976375f5acafb6d0575399b5fff9a32b4ac87564d10a55c46bdb4baed58' "$out/inputs"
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
