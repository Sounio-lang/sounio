#!/bin/bash
#SBATCH --job-name=hr120-u250
#SBATCH --partition=fpga
#SBATCH --qos=normal
#SBATCH --nodelist=dl380-dl380-proxmox
#SBATCH --gres=fpga:u250:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --chdir=/tmp
set -euo pipefail
test -z "${XCL_EMULATION_MODE:-}"
root=$1
mkdir "$root/$SLURM_JOB_ID"
cd "$root/$SLURM_JOB_ID"
cp "$root"/{board,recover_frame.hw.xclbin,uuid,device.sha256} .
sha256sum -c device.sha256
export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib
ldd -r ./board
bdf=0000:d8:00.1
mapfile -t nodes < <(cd "/sys/bus/pci/devices/$bdf/drm" && printf '%s\n' renderD*)
test "${#nodes[@]}" = 1
render="/dev/dri/${nodes[0]}"
test -c "$render"
echo "$SLURM_JOB_ID $HOSTNAME $bdf $render $(cat uuid)"
xrt=/opt/xilinx/xrt/bin/xrt-smi
"$xrt" --version
exec 9<"$render"
flock -n 9
timeout 180 ./board "$bdf" "$(cat uuid)"
"$xrt" examine -d "$bdf" --report platform
sha256sum -c device.sha256
sha256sum board.bin
echo HR120_JOB_PASS
