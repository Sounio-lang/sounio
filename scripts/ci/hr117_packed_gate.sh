#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to a rebuilt Madaros ELF}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
source scripts/lib/resolve_souc.sh
set -u
ulimit -Ss 1048576
"$SOUC_BIN" check tests/fixtures/hr117/packed.sio
PYTHONPATH="$PWD/tools/ir" python3 -B scripts/ci/hr117_packed.py
python3 -B tools/ir/bench_packed.py --count 131 --repeats 1 >/dev/null
cd formal
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
export LEAN_PATH="$tmp"
cp SCInformationPacked.lean "$tmp/Audit.lean"
for theorem in counts roundtrip recovery frame; do
    echo "#print axioms Sounio.SCInformationPacked.$theorem" >> "$tmp/Audit.lean"
done
lean "$tmp/Audit.lean" | tee "$tmp/axioms"
if grep -Eq 'sorryAx|_native|Lean.ofReduceBool' "$tmp/axioms"; then exit 1; fi
echo HR117_LEAN_PASS
