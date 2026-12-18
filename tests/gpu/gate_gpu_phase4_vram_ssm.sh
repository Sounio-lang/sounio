#!/usr/bin/env bash
# tests/gpu/gate_gpu_phase4_vram_ssm.sh — GPU Phase 4 Persistent VRAM + Pure-Sounio Kretikos-SSM Gate
#
# Usage: bash tests/gpu/gate_gpu_phase4_vram_ssm.sh
# Env:   SOUC             compiler entrypoint (default ./bin/souc)
#        MADAROS_RAW_BIN  raw Madaros ELF override
# Exit:  0 = all pass, non-zero = failure count

set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

COMPILER="${MADAROS_RAW_BIN:-${SOUC:-./bin/souc}}"
WORK="$(mktemp -d /tmp/gpu-phase4-vram-ssm-gate.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

PASS=0
FAIL=0

pass() { PASS=$((PASS + 1)); echo "PASS  $1"; }
fail() { FAIL=$((FAIL + 1)); echo "FAIL  $1: $2"; }

echo "=== GPU Phase 4 Persistent VRAM & Kretikos-SSM Gate ==="
echo "COMPILER: $COMPILER"
echo ""

if [ ! -x "$COMPILER" ]; then
    echo "FATAL: compiler not executable: $COMPILER"
    exit 1
fi

elf="$WORK/kretikos_ssm_pure_sounio_train.elf"
build_log="$WORK/build.log"

if ! timeout 600 env SOUNIO_STDLIB_PATH="$ROOT_DIR/stdlib" "$COMPILER" build \
    tests/gpu/kretikos_ssm_pure_sounio_train.sio -o "$elf" >"$build_log" 2>&1; then
    fail "build" "exit $? — $(tail -8 "$build_log" | tr '\n' ' ')"
    echo "=== summary: pass=$PASS fail=$FAIL ==="
    exit 1
fi
chmod +x "$elf"
pass "build kretikos_ssm_pure_sounio_train.sio"

for sym in \
    "libdl.so.2" \
    "libcuda.so.1" \
    "cuInit" \
    "cuDeviceGet" \
    "cuCtxCreate_v2" \
    "cuModuleLoadData" \
    "cuModuleGetFunction" \
    "cuMemAlloc_v2" \
    "cuMemcpyHtoD_v2" \
    "cuMemcpyDtoH_v2" \
    "cuLaunchKernel" \
    "cuCtxSynchronize" \
    "cuMemFree_v2" \
    "SOUNIO_GPU_FORCE_CPU"
do
    if grep -a -Fq "$sym" "$elf"; then
        pass "ELF embeds $sym"
    else
        fail "ELF embed" "missing '$sym' in $elf"
    fi
done

# Dump all 12 embedded PTX kernels via compiled Sounio binary
ptx_dump="$WORK/ptx_dump.txt"
ptx_dir="$WORK/ptx"
mkdir -p "$ptx_dir"
if SOUNIO_GPU_FORCE_CPU=1 "$elf" --dump-ptx >"$ptx_dump" 2>"$WORK/dump.err" && grep -Fq "PTX_DUMPED=12" "$ptx_dump"; then
    pass "dump 12 PTX kernels"
else
    fail "dump PTX" "failed to dump 12 PTX kernels"
fi

python3 - "$ptx_dump" "$ptx_dir" <<'PY'
import sys
from pathlib import Path
lines = Path(sys.argv[1]).read_text().splitlines()
out_dir = Path(sys.argv[2])
cur_name = None
buf = []
count = 0
for line in lines:
    if line.startswith("PTX_BEGIN:"):
        cur_name = line.split(":", 1)[1].strip()
        buf = []
    elif line.startswith("PTX_END:") and cur_name:
        text = "\n".join(buf) + "\n"
        assert ".version 7.5" in text and ".target sm_75" in text and ".visible .entry " in text, cur_name
        (out_dir / f"{cur_name}.ptx").write_text(text)
        cur_name = None
        count += 1
    elif cur_name is not None:
        buf.append(line)
assert count == 12, f"Expected 12 PTX files, got {count}"
PY
if [ $? -eq 0 ]; then
    pass "extracted 12 valid PTX 7.5 modules"
else
    fail "extract PTX" "PTX header or count validation failed"
fi

PTXAS_BIN=""
for candidate in "$(command -v ptxas 2>/dev/null || true)" "/data/devsounio/cuda-conda/bin/ptxas" "/usr/local/cuda/bin/ptxas"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
        PTXAS_BIN="$candidate"
        break
    fi
done

if [ -n "$PTXAS_BIN" ]; then
    ptxas_ok=0
    for ptx_file in "$ptx_dir"/*.ptx; do
        kname="$(basename "$ptx_file" .ptx)"
        if "$PTXAS_BIN" --gpu-name=sm_80 "$ptx_file" -o "$ptx_dir/${kname}.sm80.cubin" >/dev/null 2>&1 && \
           "$PTXAS_BIN" --gpu-name=sm_89 "$ptx_file" -o "$ptx_dir/${kname}.sm89.cubin" >/dev/null 2>&1; then
            ptxas_ok=$((ptxas_ok + 1))
        else
            fail "ptxas $kname" "sm_80/sm_89 assembly failed"
        fi
    done
    if [ "$ptxas_ok" -eq 12 ]; then
        pass "ptxas --gpu-name=sm_80 + sm_89 validated all 12 kernels"
    fi
else
    echo "INFO  ptxas not present on PATH in this environment; skipped offline ptxas step"
fi

# Run pure-Sounio trainer in deterministic CPU fallback mode
run_log="$WORK/run_force_cpu.log"
if SOUNIO_GPU_FORCE_CPU=1 "$elf" >"$run_log" 2>&1; then
    pass "run SOUNIO_GPU_FORCE_CPU=1 exits 0"
else
    fail "run SOUNIO_GPU_FORCE_CPU=1" "exit $? — $(cat "$run_log")"
fi

for marker in \
    "INTRINSICS_OK=1" \
    "GPU_ACTIVE=0" \
    "STEPS_COMPLETED=160" \
    "REFUSE_HIGH_UNCERTAINTY=1" \
    "PASS: pure-Sounio Kretikos-SSM VRAM Phase 4 benchmark"
do
    if grep -Fq "$marker" "$run_log"; then
        pass "telemetry contains $marker"
    else
        fail "telemetry" "missing '$marker' in run log"
    fi
done

# On pure CPU hosts (no /dev/nvidia0), also verify graceful dlopen/cuInit fallback without env override
if [ ! -e /dev/nvidia0 ]; then
    run_normal="$WORK/run_normal_fallback.log"
    if env -u SOUNIO_GPU_FORCE_CPU "$elf" >"$run_normal" 2>&1 && \
       grep -Fq "PASS: pure-Sounio Kretikos-SSM VRAM Phase 4 benchmark" "$run_normal"; then
        pass "normal CPU fallback without SOUNIO_GPU_FORCE_CPU"
    else
        fail "normal CPU fallback" "failed without SOUNIO_GPU_FORCE_CPU on CPU host"
    fi
fi

echo ""
echo "=== summary: pass=$PASS fail=$FAIL ==="
[ "$FAIL" -eq 0 ]
