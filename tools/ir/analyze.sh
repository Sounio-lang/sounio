#!/usr/bin/env bash
# Compile into fresh paths. The traced user program is never executed here.
set -eo pipefail
if (( $# != 7 )) || [[ "$1" != --word64 ]]; then
    echo "usage: $0 --word64 source.sio function first last input-register new-directory" >&2
    exit 2
fi
src=$(realpath "$2")
mkdir -- "$7"
out=$(realpath "$7")
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to an absolute Madaros ELF path}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
export SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
ulimit -Ss 1048576
source scripts/lib/resolve_souc.sh
set -u
"$SOUC_BIN" compile tools/ir/information.sio -o "$out/info" > "$out/engine.log" 2>&1 ||
    { tail -30 "$out/engine.log" >&2; exit 1; }
SOUNIO_NV2_IR_TRACE=1 "$MADAROS_RAW_BIN" build "$src" -o "$out/program" > "$out/compile.log" 2>&1 ||
    { tail -30 "$out/compile.log" >&2; exit 1; }
chmod u+x "$out/info"
grep '^NV2_IR ' "$out/compile.log" > "$out/program.tr"
sha256sum "$src" "$MADAROS_RAW_BIN" tools/ir/{information.sio,hr111.py} "$out"/{info,program.tr} > "$out/inputs.sha256"
python3 -B tools/ir/hr111.py "$out/info" "$out/program.tr" "$3" "$4" "$5" "$6" --word64 \
    --lean "$out/Claim.lean" > "$out/report.json"
if [[ -f "$out/Claim.lean" ]]; then
    (cd formal
     lean -o "$out/SCWordInformation.olean" SCWordInformation.lean
     LEAN_PATH="$out" lean "$out/Claim.lean") >"$out/lean.log" 2>&1 ||
        { cat "$out/lean.log" >&2; exit 1; }
fi
cat "$out/report.json"
