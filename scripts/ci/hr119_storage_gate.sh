#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?use a rebuilt HR11.9 Madaros}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
source scripts/lib/resolve_souc.sh
set -u
ulimit -Ss 1048576
"$SOUC_BIN" check examples/fpga/hr119_records.sio
PYTHONPATH="$PWD/tools/ir" python3 -B scripts/ci/hr119_storage.py
