#!/bin/bash
#SBATCH --job-name=hr-close-driver
#SBATCH --partition=cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --cpus-per-task=4
#SBATCH --mem=56G
#SBATCH --time=00:30:00
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --nodelist=gpuorangefs-multi-r740-proxmox
#SBATCH --output=/orangefs/training/hr-close-4014/driver-%j.log
set -eo pipefail
root=/orangefs/training/hr-close-4014
out="$root/$SLURM_JOB_ID"
mkdir "$out"
work=$(mktemp -d /tmp/hr-close.XXXXXXXX)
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
pin=34b4aa553f4889af32e13d948cd369566c9cbff9
cp "$root/source.pack" "$work/source.pack"
echo "72c372f92c27780b014adfdd8f84df04432bac3566677d34049eb7c078df3b08  $work/source.pack" | sha256sum -c -
echo "$pin" > .git/shallow
git index-pack --stdin < "$work/source.pack"
git -c advice.detachedHead=false checkout -q --detach "$pin"
test -z "$(git status --porcelain)"
git rev-parse HEAD HEAD^{tree} > "$out/identity"
test "$(git rev-parse HEAD)" = "$pin"
test "$(git rev-parse HEAD^{tree})" = 799aba040bdb36271ed0302d2c6aad8e874b15ee
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
ulimit -Ss 1048576
bash scripts/ci/gen2_receipt_gate.sh --pending-ok > "$out/inputs"
grep -Fx 'gen2 inputs key at HEAD: 976d91c8526c3e4f984917ca45bdc0c6fb1a256372bb01007fa3f66d4ba63d8f' "$out/inputs"
sha256sum bin/souc-{linux-x86_64,lean-single-x86_64} > "$out/seeds"
cp "$root/51472/gen1" "$work/gen1"
echo "$(cut -d' ' -f1 "$root/51472/gen1.sha256")  $work/gen1"|sha256sum -c -
export MADAROS_BIN="$work/gen1"
export SOUNIO_MADAROS_F64_LOWERING_GATE_DIR="$out"
export SOUNIO_MADAROS_F64_LOWERING_KNOWLEDGE_RUNTIME_SCRIPT=scripts/ci/knowledge_runtime_threshold_contract_gate.sh
bash scripts/ci/madaros_current_source_f64_lowering_gate.sh --knowledge-runtime-worker
