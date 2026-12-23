#!/bin/bash
#SBATCH --job-name=hr-c5
#SBATCH --partition=fpga
#SBATCH --qos=normal
#SBATCH --nodelist=dl380-dl380-proxmox
#SBATCH --gres=fpga:u250:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --chdir=/tmp
#SBATCH --no-requeue
set -euo pipefail
root=$1
stage=$2
if [[ $stage == witness ]]; then stage=hr120; fi
test -z "${XCL_EMULATION_MODE:-}"
mkdir "$root/$SLURM_JOB_ID"
cd "$root/$SLURM_JOB_ID"
read -r src digest < <(awk -v s="$stage" '$1==s {print $2,$3}' "$root/images.tsv")
cp "$root/../$src/device.sha256" .
echo "$digest  device.sha256" | sha256sum -c -
while read -r hash name; do
    cp "$root/../$src/$name" .
done < device.sha256
sha256sum -c device.sha256
export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib
unset PYTHONPATH
export PYTHONNOUSERSITE=1
bdf=0000:d8:00.1
mapfile -t nodes < <(cd "/sys/bus/pci/devices/$bdf/drm" && printf '%s\n' renderD*)
test "${#nodes[@]}" = 1
render="/dev/dri/${nodes[0]}"
test -c "$render"
uuid=-
if test -f uuid; then uuid=$(cat uuid); fi
echo "$SLURM_JOB_ID $HOSTNAME $bdf $render $uuid"
xrt=/opt/xilinx/xrt/bin/xrt-smi
"$xrt" --version
if [[ $2 == witness ]]; then
    cp "$root"/{adapter.o,witness.o,witness,objects.sha256} .
    sha256sum -c objects.sha256
    sha256sum witness
    sha256sum /opt/xilinx/xrt/lib/libxrt_coreutil.so.2
    ldd -r ./witness
    export HR_BDF=$bdf HR_UUID=$uuid
    flock -n "$render" timeout 180 ./witness
elif [[ $stage == hr120 ]]; then
    ldd -r ./board
    exec 9<"$render"
    flock -n 9
    timeout 180 ./board "$bdf" "$uuid"
else
    flock -n "$render" python3 -Bu run.py fpga
    if [[ $stage == hr107 ]]; then
        ldd -r ./session
        timeout 120 ./session "$render" "$bdf" "$uuid"
    fi
fi
"$xrt" examine -d "$bdf" --report platform
sha256sum -c device.sha256
if [[ $2 == witness ]]; then
    sha256sum witness.bin
    echo HR_C5_WITNESS_PASS
elif [[ $stage == hr120 ]]; then
    sha256sum board.bin
    echo HR120_JOB_PASS
else
    sha256sum fpga.jsonl
    echo "${stage}_JOB_PASS"
fi
