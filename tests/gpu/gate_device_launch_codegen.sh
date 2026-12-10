#!/usr/bin/env bash
# tests/gpu/gate_device_launch_codegen.sh — Phase 3b device launch ELF & CPU-fallback gate
#
# Structural + runtime fallback gate (runs on CPU-only workers without a GPU):
#   1. Builds tests/run-pass/gpu_launch_vec_slices.sio through the default native path.
#   2. Verifies the emitted ELF contains embedded `.visible .entry` PTX for all 6
#      device-eligible kernels plus `libcuda.so.1`, `cuLaunchKernel`,
#      `cuModuleLoadData`, and `SOUNIO_GPU_FORCE_CPU` in `.rodata` / ELF strings.
#   3. Executes the compiled binary under `SOUNIO_GPU_FORCE_CPU=1` and normal
#      CPU fallback, asserting `PASS: GPU launch vec_slices` and exit status 0.
#   4. Builds a refused kernel (`tests/gpu/param_plan/neg_no_output_slice.sio`)
#      and verifies it does NOT embed `cuLaunchKernel`.
#
# Usage: bash tests/gpu/gate_device_launch_codegen.sh
# Env:   SOUC            compiler entrypoint (default ./bin/souc)
#        MADAROS_RAW_BIN raw Madaros ELF, when testing a source build
# Exit:  0 = all pass, non-zero = failure count

set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

SOUC="${SOUC:-./bin/souc}"
WORK="$(mktemp -d /tmp/gpu-device-launch-codegen-gate.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

PASS=0
FAIL=0

pass() { PASS=$((PASS + 1)); echo "PASS  $1"; }
fail() { FAIL=$((FAIL + 1)); echo "FAIL  $1: $2"; }

echo "=== GPU device launch codegen gate (Phase 3b) ==="
echo "SOUC: $SOUC"
echo ""

if [ ! -x "$SOUC" ]; then
    echo "FATAL: compiler not executable: $SOUC"
    exit 1
fi

# ── Section 1: compile gpu_launch_vec_slices.sio and inspect ELF ─────────────

echo "--- Section 1: build & ELF structural inspection ---"
elf="$WORK/gpu_launch_vec_slices.elf"
build_log="$WORK/build.log"

if ! timeout 600 "$SOUC" build tests/run-pass/gpu_launch_vec_slices.sio -o "$elf" >"$build_log" 2>&1; then
    fail "build" "exit $? — $(tail -5 "$build_log" | tr '\n' ' ')"
    echo "=== summary: pass=$PASS fail=$FAIL ==="
    exit 1
fi
pass "build gpu_launch_vec_slices.sio"

elf_extract_text() {
    local bin="$1" out="$2"
    if command -v strings >/dev/null 2>&1; then
        strings -a "$bin" >"$out"
    elif command -v python3 >/dev/null 2>&1; then
        python3 - "$bin" "$out" <<'PY'
import re, sys
data = open(sys.argv[1], "rb").read()
with open(sys.argv[2], "w", encoding="utf-8", errors="ignore") as f:
    for m in re.finditer(rb"[\x20-\x7e\n\r\t]{4,}", data):
        f.write(m.group(0).decode("ascii", errors="ignore") + "\n")
PY
    else
        tr -cd '\11\12\15\40-\176' <"$bin" >"$out"
    fi
}

rodata_dump="$WORK/rodata.txt"
all_strings="$WORK/strings.txt"
elf_extract_text "$elf" "$all_strings"
if command -v readelf >/dev/null 2>&1; then
    readelf -p .rodata "$elf" >"$rodata_dump" 2>/dev/null || cp "$all_strings" "$rodata_dump"
else
    cp "$all_strings" "$rodata_dump"
fi

for sym in \
    ".visible .entry vec_mul_launch(" \
    ".visible .entry vec_sub_in_place_launch(" \
    ".visible .entry vec_scale_out_launch(" \
    ".visible .entry vec_scale_in_place_launch(" \
    ".visible .entry vec_add_scalar_in_place_launch(" \
    ".visible .entry vec_div_scalar_out_launch(" \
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
    if grep -Fq "$sym" "$rodata_dump" || grep -Fq "$sym" "$all_strings" || grep -a -Fq "$sym" "$elf"; then
        pass "ELF embeds $sym"
    else
        fail "ELF embed" "missing '$sym' in $elf"
    fi
done

if command -v readelf >/dev/null 2>&1; then
    if readelf -d "$elf" 2>/dev/null | grep -Fq "libdl.so.2"; then
        pass "ELF DT_NEEDED libdl.so.2"
    else
        fail "ELF DT_NEEDED" "missing libdl.so.2 dynamic entry"
    fi
elif grep -a -Fq "libdl.so.2" "$elf"; then
    pass "ELF embeds libdl.so.2"
else
    fail "ELF libdl.so.2" "missing libdl.so.2 in $elf"
fi

# ── Section 2: CPU-fallback & SOUNIO_GPU_FORCE_CPU=1 execution ───────────────

echo ""
echo "--- Section 2: runtime execution (CPU fallback & force-CPU) ---"

run_force_log="$WORK/run_force_cpu.log"
SOUNIO_GPU_FORCE_CPU=1 timeout 60 "$elf" >"$run_force_log" 2>&1
rc_force=$?
if [ "$rc_force" -eq 0 ] && grep -Fq "PASS: GPU launch vec_slices" "$run_force_log"; then
    pass "runtime SOUNIO_GPU_FORCE_CPU=1 (rc=0)"
else
    fail "runtime SOUNIO_GPU_FORCE_CPU=1" "rc=$rc_force out=$(tr '\n' ' ' <"$run_force_log")"
fi

run_fb_log="$WORK/run_fallback.log"
env -u SOUNIO_GPU_FORCE_CPU timeout 60 "$elf" >"$run_fb_log" 2>&1
rc_fb=$?
if [ "$rc_fb" -eq 0 ] && grep -Fq "PASS: GPU launch vec_slices" "$run_fb_log"; then
    pass "runtime normal CPU fallback (rc=0)"
else
    fail "runtime normal CPU fallback" "rc=$rc_fb out=$(tr '\n' ' ' <"$run_fb_log")"
fi

# ── Section 3: refused shape stays CPU-only (no cuLaunchKernel) ──────────────

echo ""
echo "--- Section 3: refused shape stays CPU-only ---"
neg_elf="$WORK/neg_no_output_slice.elf"
neg_log="$WORK/neg_build.log"
if timeout 600 "$SOUC" build tests/gpu/param_plan/neg_no_output_slice.sio -o "$neg_elf" >"$neg_log" 2>&1; then
    neg_strings="$WORK/neg_strings.txt"
    elf_extract_text "$neg_elf" "$neg_strings"
    if grep -Fq "cuLaunchKernel" "$neg_strings" || grep -a -Fq "cuLaunchKernel" "$neg_elf"; then
        fail "neg_no_output_slice" "refused kernel unexpectedly embedded cuLaunchKernel"
    else
        pass "neg_no_output_slice stays CPU-only"
    fi
else
    fail "neg_no_output_slice" "build failed unexpectedly (rc=$?)"
fi

echo ""
echo "=== summary: pass=$PASS fail=$FAIL ==="
[ "$FAIL" -eq 0 ]
