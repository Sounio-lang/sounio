#!/bin/bash
#SBATCH --job-name=hr-local-u250
#SBATCH --partition=fpga
#SBATCH --qos=normal
#SBATCH --gres=fpga:u250:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --chdir=/tmp
#SBATCH --no-requeue
set -euo pipefail
test -z "${XCL_EMULATION_MODE:-}"
root=$1
mkdir "$root/$SLURM_JOB_ID"
cd "$root/$SLURM_JOB_ID"
cp "$root"/{resident.hw.xclbin,uuid,board,v16.txt,v32.txt,device.sha256} .
sha256sum -c device.sha256
export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib
xrt=/opt/xilinx/xrt/bin/xrt-smi
ldd -r ./board
sha256sum /opt/xilinx/xrt/lib/libxrt_coreutil.so.2
"$xrt" --version
mapfile -t nodes < <(find -L /sys/bus/pci/drivers/xocl/????:??:??.?/drm -maxdepth 1 -name 'renderD*')
test "${#nodes[@]}" = 1
render=/dev/dri/${nodes[0]##*/}
bdf=$(basename "$(dirname "$(dirname "${nodes[0]}")")")
test -c "$render"
exec 9<"$render"
flock -n 9
echo "$SLURM_JOB_ID $HOSTNAME $bdf $render"
"$xrt" examine -d "$bdf" --report platform
timeout 360 ./board "$bdf" "$(cat uuid)"
"$xrt" examine -d "$bdf" --report platform
sha256sum -c device.sha256
sha256sum board.bin
echo HR_LOCAL_PHYSICAL_PASS
