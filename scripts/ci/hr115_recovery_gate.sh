#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to a rebuilt Madaros ELF}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
source scripts/lib/resolve_souc.sh
set -u
ulimit -Ss 1048576
"$SOUC_BIN" check tests/fixtures/hr115/recovery.sio
PYTHONPATH="$PWD/tools/ir" python3 -B scripts/ci/hr115_recovery.py
cd formal
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
export LEAN_PATH="$tmp"
lean -o "$tmp/SCInformationAffine.olean" SCInformationAffine.lean
cp SCInformationRecovery.lean "$tmp/Audit.lean"
for theorem in tag_range reassemble lower_bound record_eq certified minimal_bits; do
    echo "#print axioms Sounio.SCInformationRecovery.$theorem" >> "$tmp/Audit.lean"
done
lean "$tmp/Audit.lean" | tee "$tmp/axioms"
if grep -Eq 'sorryAx|_native|Lean.ofReduceBool' "$tmp/axioms"; then exit 1; fi
echo HR115_LEAN_PASS
