#!/bin/bash
# With one argument, prepare a fresh experiment. With two, audit a completed one.
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?use rebuilt Madaros}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
source scripts/lib/resolve_souc.sh
set -u
ulimit -Ss 1048576
if (( $# < 1 || $# > 2 )); then echo "usage: $0 fresh-dir [completed-dir]" >&2; exit 2; fi
src=tests/fixtures/hr119/holdout.sio
python3 -B tools/ir/packed_hls.py "$src" scale 16385 "$1" >&2
"$SOUC_BIN" compile "$src" -t fpga-u250 -o "$1.native.cpp" >"$1.plan" 2>&1
grep -Fx 'SIO_FPGA_STORAGE_V1 records=16385 width=9 ii=1 layout=packed memory=uram blocks=2 model=geometry' "$1.plan" >&2
cmp "$1.native.cpp" "$1/packed_uram.cpp"
cp "$1.native.cpp" "$1/packed_uram.cpp"
(cd "$1" && sha256sum -c input.sha256) >&2
if (( $# == 2 )); then
    PYTHONPATH=scripts/ci python3 -B - "$1" "$2" <<'PY'
import json
from fractions import Fraction
from pathlib import Path
import sys
from hr118_audit import audit

report = audit(Path(sys.argv[1]), Path(sys.argv[2]), 16385, 9)
def rank(name):
    cells = report["variants"][name]["vivado_ooc"]
    pressure = Fraction(cells["RAMB36E2"] - 1, 2687) + Fraction(cells["URAM288"], 1280)
    return pressure, cells["LUT"]

report["selection"] = "packed_uram"
report["mapped_order"] = sorted(report["variants"], key=rank)
if report["mapped_order"][0] != report["selection"]:
    raise ValueError("prediction disagrees with mapped ranking")
report["layout"] = json.loads(Path(sys.argv[1], "layout.json").read_text())
print(json.dumps(report, indent=2))
PY
fi
