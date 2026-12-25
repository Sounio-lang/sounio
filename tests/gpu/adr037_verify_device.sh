#!/usr/bin/env bash
# Run the generated R3 ELF under a forwarding driver and check all 18 calls.
set -euo pipefail
elf=$1
trace=$2
driver=$(ldconfig -p | awk '/libcuda.so.1 / && /x86-64|AArch64|aarch64/ {print $NF; exit}' || true)
[[ "$driver" == /* && -f "$driver" ]] || { echo "CUDA driver unavailable" >&2; exit 1; }
log=$(mktemp)
trap 'rm -f "$log"' EXIT
ADR037_DRIVER="$driver" LD_LIBRARY_PATH="$trace:${LD_LIBRARY_PATH:-}" "$elf" 2>"$log" || { cat "$log" >&2; exit 1; }
cat "$log" >&2
{
  echo 'CUDA_DONE sol_forensic_kernel 131072'
  echo 'CUDA_DONE __rev_inv_sol_forensic_kernel 131072'
  for i in {1..6}; do echo 'CUDA_DONE sol_forensic_kernel 128'; done
  for i in {1..6}; do echo 'CUDA_DONE __rev_inv_sol_forensic_kernel 128'; done
  for i in 1 2; do echo 'CUDA_DONE sol_forensic_kernel 128'; done
  for i in 1 2; do echo 'CUDA_DONE __rev_inv_sol_forensic_kernel 3072'; done
} | diff -u - <(grep '^CUDA_DONE ' "$log")
