#!/usr/bin/env bash
# scripts/benchmarks/run_kretikos_ssm_vram_bench.sh — Pure-Sounio Kretikos-SSM VRAM Benchmark
#
# Builds tests/gpu/kretikos_ssm_pure_sounio_train.sio into a standalone native ELF
# via Madaros and records wall-clock latency + telemetry.
#
# Safety ([GPU-GUARD]):
#   Defaults to CPU fallback mode (SOUNIO_GPU_FORCE_CPU=1) so it never touches an
#   occupied GPU unintentionally. Set ALLOW_GPU_BENCH=1 on a dedicated GPU node lease
#   to benchmark persistent CUDA Driver VRAM execution vs SOUNIO_GPU_FORCE_CPU=1.
#
# Usage:
#   bash scripts/benchmarks/run_kretikos_ssm_vram_bench.sh
#   ALLOW_GPU_BENCH=1 bash scripts/benchmarks/run_kretikos_ssm_vram_bench.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

SOUC="${SOUC:-./bin/souc}"
BENCH_DIR="${BENCH_DIR:-$(mktemp -d /tmp/kretikos-vram-bench.XXXXXX)}"
ELF_BIN="$BENCH_DIR/kretikos_ssm_pure_sounio_train.elf"

echo "=== Kretikos-SSM Pure-Sounio VRAM Benchmark ==="
echo "ROOT_DIR=$ROOT_DIR"
echo "SOUC=$SOUC"
echo "BENCH_DIR=$BENCH_DIR"

if [ ! -x "$SOUC" ]; then
    echo "ERROR: compiler not executable: $SOUC" >&2
    exit 1
fi

t_build_start="$(date +%s%3N)"
SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}" \
    "$SOUC" build tests/gpu/kretikos_ssm_pure_sounio_train.sio -o "$ELF_BIN"
t_build_end="$(date +%s%3N)"
echo "BUILD_MS=$((t_build_end - t_build_start))"

echo "--- Run 1: CPU Fallback Baseline (SOUNIO_GPU_FORCE_CPU=1) ---"
t_cpu_start="$(date +%s%3N)"
SOUNIO_GPU_FORCE_CPU=1 "$ELF_BIN" | sed 's/^/[CPU] /'
t_cpu_end="$(date +%s%3N)"
echo "CPU_WALL_MS=$((t_cpu_end - t_cpu_start))"

if [ "${ALLOW_GPU_BENCH:-0}" = "1" ]; then
    echo "--- Run 2: Dedicated GPU Persistent VRAM Mode (ALLOW_GPU_BENCH=1) ---"
    t_gpu_start="$(date +%s%3N)"
    env -u SOUNIO_GPU_FORCE_CPU "$ELF_BIN" | sed 's/^/[GPU] /'
    t_gpu_end="$(date +%s%3N)"
    echo "GPU_WALL_MS=$((t_gpu_end - t_gpu_start))"
else
    echo "--- Skipping GPU mode (ALLOW_GPU_BENCH!=1; [GPU-GUARD] active) ---"
fi
