#!/bin/bash
#SBATCH -J fma-fixture
#SBATCH -p gpu-orangefs
#SBATCH --qos=gpuorangefs
#SBATCH --gres=gpu:quadro_rtx_8000:1
#SBATCH --chdir=/tmp
#SBATCH --time=00:12:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=/orangefs/training/claude/n10-arith-paper/fma-census/%x-%j.log
set -euo pipefail
ulimit -s unlimited
D=/orangefs/training/claude/n10-arith-paper/fma-census
build=${1:?Pass the successful CPU build job ID}
bindir="$D/build-$build"
art="$D/fixture-$SLURM_JOB_ID"
mkdir "$art"
(cd "$bindir" && sha256sum -c binaries.sha256)
gpu=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '$1=="Quadro RTX 8000" {print $2}')
[[ "$gpu" == GPU-* && "$gpu" != *$'\n'* ]]
export CUDA_VISIBLE_DEVICES="$gpu" SOUNIO_CUDA_DEVICE=0
nvidia-smi -i "$gpu" --query-gpu=name,uuid,driver_version,memory.free,memory.used --format=csv
free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
if ((free < 512)); then exit 75; fi

# The archived native runtime can leave a CUDA helper alive after exit.
# Reap our own child using the exit status of its zombie thread-group leader.
run_owned() {
    local name=$1 pid status rc=0
    "$bindir/$name" > "$art/$name.log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        status=$(awk '$3=="Z" {print $52}' "/proc/$pid/stat" 2>/dev/null || true)
        if [[ "$status" =~ ^[0-9]+$ ]]; then
            printf 'zombie_leader_wait_status=%s\n' "$status" > "$art/$name.exit"
            kill -KILL "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
            if ((status & 127)); then return "$((128+(status & 127)))"; fi
            return "$((status >> 8))"
        fi
        sleep 1
    done
    wait "$pid" || rc=$?
    return "$rc"
}

pos=0 neg=0 timing=0
run_owned fixture || pos=$?
run_owned fixture-negative || neg=$?
run_owned timing || timing=$?
cat "$art/"{fixture,fixture-negative,timing}.log
if ((pos != 0 || neg != 1 || timing != 0)); then
    echo "fixture_rc=$pos negative_rc=$neg timing_rc=$timing"
    exit 1
fi
grep -Fx FMA_FIXTURE_PASS "$art/fixture.log"
grep -Fx FMA_FIXTURE_FAIL "$art/fixture-negative.log"
grep -Fx CENSUS_TIMING_PASS "$art/timing.log"
awk '
    $1=="FMA_FIXTURE" {
        split($3,e,"="); split($4,o,"=")
        if ($5!="bits_ok=1" || e[2]<0 || o[2]!=0 || seen[$2 " " $6]++) bad=1
        cases++
        if (e[2]>0) positive++
    }
    END {exit bad || positive!=12 || cases!=13}
' "$art/fixture-negative.log"
awk '$1=="TIMING" && $2>0 && $4==1 {
         if (!best || $3<best) { best=$3; stride=$2 }
         n++
     }
     END { if (n!=3 || !best) exit 1; print stride, best }
' "$art/timing.log" > "$art/layout.txt"
echo "GPU_FIXTURE_PASS build=$build"
