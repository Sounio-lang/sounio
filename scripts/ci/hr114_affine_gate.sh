#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to a rebuilt Madaros ELF}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
source scripts/lib/resolve_souc.sh
set -u
ulimit -Ss 1048576
"$SOUC_BIN" check tests/fixtures/hr114/affine.sio
PYTHONPATH="$PWD/tools/ir" python3 -B scripts/ci/hr114_affine.py
cd formal
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
cp SCInformationAffine.lean "$tmp/Audit.lean"
for theorem in normalized certified odd_unit fixed_collision even_collision side_collision; do
    echo "#print axioms Sounio.SCInformationAffine.$theorem" >> "$tmp/Audit.lean"
done
lean "$tmp/Audit.lean" | tee "$tmp/axioms"
if grep -Eq 'sorryAx|_native|Lean.ofReduceBool' "$tmp/axioms"; then exit 1; fi
echo HR114_LEAN_PASS
