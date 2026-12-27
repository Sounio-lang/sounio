#!/bin/bash
set -eo pipefail
if (( $# > 1 )); then echo "usage: $0 [experiment-directory]" >&2; exit 2; fi
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to rebuilt Madaros}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
source scripts/lib/resolve_souc.sh
set -u
ulimit -Ss 1048576
export PYTHONPATH="$PWD/tools/ir"
"$SOUC_BIN" check tests/fixtures/hr117/packed.sio
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
python3 -B tools/ir/packed_hls.py tests/fixtures/hr117/packed.sio pipeline 16387 "$tmp/run"
cmp "$tmp/run.lean" tests/fixtures/hr117/Certificate.lean
python3 -B scripts/ci/hr118_test.py "$tmp"
if [[ $# == 1 ]]; then
    python3 -B scripts/ci/hr118_audit.py "$tmp/run" "$1"
fi
cd formal
export LEAN_PATH="$tmp"
lean -o "$tmp/SCInformationPacked.olean" SCInformationPacked.lean
cp SCInformationForward.lean "$tmp/Audit.lean"
for theorem in empty specialize invariant decode different_banks; do
    echo "#print axioms Sounio.SCInformationForward.$theorem" >>"$tmp/Audit.lean"
done
lean "$tmp/Audit.lean" | tee "$tmp/axioms"
if grep -Eq 'sorryAx|_native|Lean.ofReduceBool' "$tmp/axioms"; then exit 1; fi
echo HR118_LEAN_PASS
