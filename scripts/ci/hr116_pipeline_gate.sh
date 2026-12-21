#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to a rebuilt Madaros ELF}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
source scripts/lib/resolve_souc.sh
set -u
ulimit -Ss 1048576
"$SOUC_BIN" check tests/fixtures/hr116/pipeline.sio
PYTHONPATH="$PWD/tools/ir" python3 -B scripts/ci/hr116_pipeline.py
cd formal
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
export LEAN_PATH="$tmp"
for module in SCInformationAffine SCInformationRecovery; do
    lean -o "$tmp/$module.olean" "$module.lean"
done
cp SCInformationPipeline.lean "$tmp/Audit.lean"
for theorem in append_correct fold_correct collapse_correct certified_pipeline minimal_bits compose_width width_witness fold_width global_width; do
    echo "#print axioms Sounio.SCInformationPipeline.$theorem" >> "$tmp/Audit.lean"
done
lean "$tmp/Audit.lean" | tee "$tmp/axioms"
if grep -Eq 'sorryAx|_native|Lean.ofReduceBool' "$tmp/axioms"; then exit 1; fi
echo HR116_LEAN_PASS
