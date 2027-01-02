#!/usr/bin/env bash
# SOUNIO_A64_LINUX_EXEC helper: run a static aarch64-linux ELF under QEMU user-mode.
# Intended for x86_64 CI runners that lack an ARM host. On a Linux/aarch64 host,
# leave SOUNIO_A64_LINUX_EXEC unset so the gate executes directly on silicon.
set -euo pipefail
[[ $# -eq 1 ]] || { echo "usage: exec_a64_linux_qemu.sh <elf>" >&2; exit 2; }
QEMU="$(command -v qemu-aarch64 || command -v qemu-aarch64-static || true)"
[[ -n "$QEMU" ]] || { echo "error: qemu-aarch64 not found (install package qemu-user)" >&2; exit 2; }
exec timeout 15 "$QEMU" "$1"
