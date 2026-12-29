#!/usr/bin/env bash
# Prediction (recorded before first run; full text in C/PREDICTION.md):
# - Coordinator P1: solver_ok, input_ok, flag_ok hold in all 8,000 rows.
# - Coordinator P2: S and C agree on all yes/no columns and within 1e-9 rel on err, eff > 1e-40*u.
# - Coordinator P3: Family A gives 0 refusals with status 4.
# - C1: All closed-form rational checks pass; Family D h=1 2-axis GLS mean == fuse_seq(1,2) mean.
# - C2: Family A hits lambda=1 (D=0) in 0..8 rows (expected 1.82) and 0 status-4 refusals.
# - C3: Families C & D contrast matrices G are strictly PD across all rows and perturbations.
# - C4: Job completes within 60 s wall time and < 512 MiB MaxRSS on cpu-hpc.
#SBATCH --job-name=l5-s8-twin-c
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/l5-section8/C/logs/slurm-%j.log
set -euo pipefail

mode="${1:-auto}"
base=/orangefs/training/claude/l5-section8
c_dir="$base/C"
s_dir="$base/S"
work="/tmp/l5-s8-twin-c-${SLURM_JOB_ID}"
trap 'rm -rf "$work"' EXIT

mkdir -p "$c_dir/logs" "$work/home" "$work/tmp" "$work/cxx"

date -u +"%Y-%m-%dT%H:%M:%SZ"
hostname
uname -a

export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache" LC_ALL=C
ulimit -c 0

# Unpack C++23 + GMP toolchain in worker /tmp
root=/orangefs/training/claude/l5-joint-differences-fix/fix4
dep=/orangefs/training/claude/l5-joint-near-identical/deps/unpacked/usr
tar xzf "$root/cxx.tgz" -C "$work/cxx"
tar xzf "$root/asm.tgz" -C "$work/cxx"

compile_cxx() {
    local d="$work/cxx" src=$1 exe=$2
    local l=$d/lib inc=$d/usr/include libs=$dep/lib/x86_64-linux-gnu
    local run=("$l/ld-linux-x86-64.so.2" --library-path "$l")
    "${run[@]}" "$d/bin/cc1plus" -quiet -std=c++23 -D_GNU_SOURCE -O2 -ffp-contract=off -fexceptions -nostdinc -nostdinc++ \
        -isystem "$inc/c++/14" -isystem "$inc/x86_64-linux-gnu/c++/14" -isystem "$inc/c++/14/backward" \
        -isystem "$d/usr/lib/gcc/x86_64-linux-gnu/14/include" -isystem "$dep/include" \
        -isystem "$dep/include/x86_64-linux-gnu" -isystem "$inc/x86_64-linux-gnu" -isystem "$inc" \
        "$src" -o "$exe.s"
    "${run[@]}" "$d/bin/x86_64-linux-gnu-as" -o "$exe.o" "$exe.s"
    "${run[@]}" "$d/bin/x86_64-linux-gnu-ld.bfd" -static -o "$exe" "$l/crt1.o" "$l/crti.o" "$l/crtbeginT.o" "$exe.o" \
        --start-group "$libs"/{libmpfr,libgmpxx,libgmp}.a "$l"/{libstdc++,libm-2.41,libmvec,libgcc,libgcc_eh,libc,libc_nonshared}.a --end-group \
        "$l/crtend.o" "$l/crtn.o"
}

echo "=== Compiling twin_c.cpp ==="
sha256sum "$c_dir/src/twin_c.cpp"
compile_cxx "$c_dir/src/twin_c.cpp" "$work/twin_c"

if [[ "$mode" == "prepare" ]]; then
    echo "=== Running twin_c prepare ==="
    "$work/twin_c" prepare "$c_dir"
elif [[ "$mode" == "judge" ]]; then
    echo "=== Running twin_c judge ==="
    "$work/twin_c" judge "$c_dir" "$s_dir"
else
    if [[ -f "$s_dir/inputs.tsv" && -f "$s_dir/outputs.tsv" ]]; then
        echo "=== Auto mode: S tables found, running prepare + judge ==="
        "$work/twin_c" prepare "$c_dir"
        "$work/twin_c" judge "$c_dir" "$s_dir"
    else
        echo "=== Auto mode: S tables not yet present, running prepare ==="
        "$work/twin_c" prepare "$c_dir"
    fi
fi

sha256sum "$c_dir/inputs.tsv"
if [[ -f "$c_dir/table.tsv" ]]; then
    sha256sum "$c_dir/table.tsv" "$c_dir/summary.txt"
fi
date -u +"%Y-%m-%dT%H:%M:%SZ"
