#!/usr/bin/env bash
# Parallel sharded cache pre-warming + turbo build driver for Madaros.
#
# Usage:
#   scripts/dev/madaros_turbo_build.sh [-j N] [--cache-dir DIR] [--compiler BIN] [--mode into_acc|place] <src.sio> <out.elf>
#
# When -j N (N > 1) is given on a cold cache, spawns N parallel Madaros shard workers
# (SOUNIO_LOWER_SHARD_MOD=N SOUNIO_LOWER_SHARD_REM=r SOUNIO_LOWER_PREWARM_ONLY=1)
# to populate SOUNIO_MODULE_IR_CACHE_DIR concurrently across CPU cores, then runs
# the final build against the warm cache.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JOBS=1
CACHE_DIR="${SOUNIO_MODULE_IR_CACHE_DIR:-$ROOT_DIR/.cache/madaros-module-ir}"
COMPILER="${MADAROS_BIN:-${SOUNIO_MADAROS_BIN:-$ROOT_DIR/bin/madaros-linux-x86_64}}"
MODE="${SOUNIO_MADAROS_DEP_MERGE:-into_acc}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -j)
      JOBS="${2:?missing value for -j}"
      shift 2
      ;;
    -j*)
      JOBS="${1#-j}"
      shift
      ;;
    --cache-dir)
      CACHE_DIR="${2:?missing value for --cache-dir}"
      shift 2
      ;;
    --compiler)
      COMPILER="${2:?missing value for --compiler}"
      shift 2
      ;;
    --mode)
      MODE="${2:?missing value for --mode}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "error: unknown option: $1" >&2
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -lt 2 ]]; then
  echo "usage: $0 [-j N] [--cache-dir DIR] [--compiler BIN] [--mode into_acc|place] <src.sio> <out.elf>" >&2
  exit 2
fi

SRC="$1"
OUT="$2"

if ! [[ "$JOBS" =~ ^[0-9]+$ ]] || [[ "$JOBS" -lt 1 ]]; then
  echo "error: -j must be a positive integer, got '$JOBS'" >&2
  exit 2
fi

if [[ "$MODE" != "into_acc" && "$MODE" != "place" ]]; then
  echo "error: --mode must be 'into_acc' or 'place', got '$MODE'" >&2
  exit 2
fi

if [[ ! -x "$COMPILER" ]]; then
  echo "error: compiler binary not executable: $COMPILER" >&2
  exit 1
fi

mkdir -p "$CACHE_DIR" "$(dirname "$OUT")"
ulimit -s unlimited 2>/dev/null || ulimit -s 1048576 2>/dev/null || true
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
export SOUNIO_NV2_HANDLE_LOG2="${SOUNIO_NV2_HANDLE_LOG2:-28}"
export SOUNIO_MODULE_IR_CACHE_DIR="$CACHE_DIR"

if [[ "$MODE" == "place" ]]; then
  export SOUNIO_MADAROS_DEP_MERGE=place
else
  unset SOUNIO_MADAROS_DEP_MERGE || true
fi

if [[ "$JOBS" -gt 1 ]]; then
  echo "[madaros-turbo] pre-warming module IR cache ($MODE) with -j $JOBS -> $CACHE_DIR"
  PREWARM_LOGS="$(mktemp -d "${TMPDIR:-/tmp}/madaros-turbo-prewarm.XXXXXX")"
  trap 'rm -rf "$PREWARM_LOGS"' EXIT
  pids=()
  for ((r = 0; r < JOBS; r++)); do
    (
      export SOUNIO_LOWER_SHARD_MOD="$JOBS"
      export SOUNIO_LOWER_SHARD_REM="$r"
      export SOUNIO_LOWER_PREWARM_ONLY=1
      "$COMPILER" build "$SRC" -o "$PREWARM_LOGS/unused.$r.elf"
    ) >"$PREWARM_LOGS/shard.$r.log" 2>&1 &
    pids+=($!)
  done
  prewarm_fail=0
  for ((r = 0; r < JOBS; r++)); do
    if ! wait "${pids[$r]}"; then
      echo "[madaros-turbo] shard $r failed; tail:" >&2
      tail -20 "$PREWARM_LOGS/shard.$r.log" >&2 || true
      prewarm_fail=1
    fi
  done
  if [[ "$prewarm_fail" -ne 0 ]]; then
    echo "error: parallel pre-warm failed" >&2
    exit 1
  fi
  echo "[madaros-turbo] pre-warm complete ($(find "$CACHE_DIR" -maxdepth 1 -name '*.smdc' | wc -l) entries)"
fi

unset SOUNIO_LOWER_SHARD_MOD SOUNIO_LOWER_SHARD_REM SOUNIO_LOWER_PREWARM_ONLY || true
exec "$COMPILER" build "$SRC" -o "$OUT"
