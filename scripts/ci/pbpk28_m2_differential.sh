#!/usr/bin/env bash
# Replay both original M2 streams with an independent full-ledger solve on
# each draw. Run in an isolated source tree so a cache or stdlib override
# cannot silently substitute the uninstrumented version.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?set to a fresh Madaros build}"
madaros=$(realpath "$MADAROS_RAW_BIN")
lean=$(realpath bin/souc-lean-single-x86_64)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R stdlib "$work/"
cp tests/run-pass/pbpk28_m2_hierarchical_prior.sio "$work/test.sio"
cp tests/run-pass/fixtures/pbpk28_m2.txt "$work/expected"
cd "$work"
export SOUNIO_STDLIB_PATH="$work/stdlib"
file=stdlib/darwin_pbpk/validation/pbpk28_mc_cross_validation.sio
python3 - "$file" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
src = p.read_text()
# Only the instrumented copy emits the two completion markers.
start = src.index("fn mc28_run_hierarchical(")
idx = src.index(") -> MC28Result with Mut,", start)
src = src[:idx] + src[idx:].replace("with Mut,", "with IO, Mut,", 1)
call = "let auc   = mc28_hierarchical_auc(prm_s, dose_mg)"
if src.count(call) != 1:
    raise SystemExit("M2 solve site missing or ambiguous")
p.write_text(src.replace(call, call + '''
        if f64_to_bits(auc) != f64_to_bits(mc28_auc_fast(prm_s, dose_mg)) {
            panic("M2 AUC differs from the full ledger")
        }
        if iter == 1999 { println("M2_DRAWS_VERIFIED") }'''))
PY
for engine in lean madaros; do
    if [[ $engine == lean ]]; then
        "$lean" test.sio "$engine.elf"
    else
        "$madaros" test.sio -o "$engine.elf"
    fi
    chmod +x "$engine.elf"
    timeout 300 "./$engine.elf" >"$engine.out"
    test "$(grep -cx M2_DRAWS_VERIFIED "$engine.out")" = 2
    sed '/^M2_DRAWS_VERIFIED$/d' "$engine.out" | cmp - expected
    echo "M2 $engine verified 4000 AUC values against the full ledger"
done
