#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to the rebuilt Madaros ELF}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
source scripts/lib/resolve_souc.sh
set -u
ulimit -Ss 1048576
"$SOUC_BIN" check tests/fixtures/hr112/contracts.sio
python3 -B scripts/ci/hr112_contracts.py "$MADAROS_RAW_BIN"
cd formal
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
cp SCInformationContract.lean "$tmp/Audit.lean"
for lemma in table collision recovery fixed_side unconditional needs_side; do
    echo "#print axioms Sounio.SCInformationContract.$lemma" >> "$tmp/Audit.lean"
done
lean "$tmp/Audit.lean" | tee "$tmp/axioms"
if grep -Eq 'sorryAx|_native|Lean.ofReduceBool' "$tmp/axioms"; then exit 1; fi
echo HR112_LEAN_PASS
