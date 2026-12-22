#!/bin/bash
#SBATCH --job-name=hr-c6-gen2
#SBATCH --partition=cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --cpus-per-task=4
#SBATCH --mem=56G
#SBATCH --time=04:00:00
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --nodelist=r740b-r740b-proxmox
#SBATCH --output=/orangefs/training/hr-c6-20261221/main/bootstrap-%j.log
set -eo pipefail
root=/orangefs/training/hr-c6-20261221/main
out="$root/$SLURM_JOB_ID"
mkdir "$out"
work=$(mktemp -d /tmp/hr-c6.XXXXXXXX)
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
pin=8f23004cee92bd3dd65cb88473dd85d6fc0f97df
cp "$root/source.pack" "$work/source.pack"
echo "e25ec6497a294672f2a84c50208a7ef297481510bdf630d56a5941a58faba6ce  $work/source.pack" | sha256sum -c -
echo "$pin" > .git/shallow
git index-pack --stdin < "$work/source.pack"
echo "3450ee795a46bf6a91ad0451be2407f12a9d1e26059bf7c30de6ec92ca6be32f  $root/receipt.pack" |sha256sum -c -
git index-pack --stdin < "$root/receipt.pack"
git -c advice.detachedHead=false checkout -q --detach "$pin"
test -z "$(git status --porcelain)"
git rev-parse HEAD HEAD^{tree} > "$out/identity"
test "$(git rev-parse HEAD)" = "$pin"
test "$(git rev-parse HEAD^{tree})" = 2436faf71b6595ab1b7dbe59e389b07aec0a0485
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
ulimit -Ss 1048576
bash scripts/ci/gen2_receipt_gate.sh --pending-ok > "$out/inputs"
grep -Fx 'gen2 inputs key at HEAD: 27e5d50c5079b3c0f9ce0fa2d1af1a0b3c7a2e403ce98ad96759e964e3701b84' "$out/inputs"
sha256sum bin/souc-{linux-x86_64,lean-single-x86_64} > "$out/seeds"
bash scripts/ci/build_modular_madaros.sh "$work/gen1" > "$out/build.log" 2>&1
chmod +x "$work/gen1"
export MADAROS_BIN="$work/gen1"
cp "$work/gen1" "$out/gen1"
sha256sum "$work/gen1" > "$out/gen1.sha256"
