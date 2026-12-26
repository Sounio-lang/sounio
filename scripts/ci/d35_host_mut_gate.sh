#!/usr/bin/env bash
# Compare the same D-35 stores on each engine. Set MADAROS_RAW_BIN for a rebuild.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# Keep the paired imported stores identical apart from the effect clause.
echo 'pub var TOTAL: i64 = 0' > "$tmp/tally.sio"
cat > "$tmp/imported_store.sio" <<'SIO'
use tally::{TOTAL}
fn bump() { TOTAL = 42 }
fn main() {}
SIO
sed 's/bump() {/bump() with Mut {/' "$tmp/imported_store.sio" > "$tmp/permitted_store.sio"
cat > "$tmp/caller.sio" <<'SIO'
var TOTAL: i64 = 0
fn bump() with Mut { TOTAL = 42 }
fn caller() { bump() }
fn main() {}
SIO

failed=0
for engine in madaros lean_single; do
    export SOUNIO_SOUC_ENGINE="$engine"
    for src in tests/run-pass/d35_local_reassignment_is_pure.sio \
               tests/compile-fail/d35_{exclusive_slice,global_projection,global_scalar}_requires_mut.sio \
               tests/compile-fail/global_write_still_requires_mut_issue_2834.sio \
               tests/compile-fail/excl_ref_write_still_requires_mut_issue_2834.sio \
               "$tmp"/{imported_store,permitted_store,caller}.sio; do
        file=$src
        if [[ $engine == lean_single && $src == tests/*/d35_* ]]; then
            # E260 would mask the actual store on the seed.
            file="$tmp/${src##*/}"
            sed 's/d35_counter += /d35_counter = d35_counter + /' "$src" > "$file"
        fi
        result=FAIL
        if [[ $src == tests/run-pass/* ]]; then
            if "$SOUC_BIN" run "$file" >"$tmp/log" 2>&1 && grep -Fxq D35_LOCAL_REASSIGNMENT_OK "$tmp/log"; then
                result=PASS
            fi
        elif [[ $src == "$tmp/permitted_store.sio" ]]; then
            if "$SOUC_BIN" check "$file" >"$tmp/log" 2>&1; then result=PASS; fi
        else
            rc=0
            "$SOUC_BIN" check "$file" >"$tmp/log" 2>&1 || rc=$?
            if [[ $rc == 1 ]] && grep -Fq 'error[E035]' "$tmp/log" &&
                ! grep -F 'error[' "$tmp/log" | grep -Fv 'error[E035]' &&
                { [[ $engine == lean_single ]] || grep -Fq '(missing: Mut)' "$tmp/log"; }; then
                result=PASS
            fi
        fi
        printf '%s\t%s\t%s\n' "$engine" "${src##*/}" "$result"
        if [[ $result == FAIL ]]; then
            tail -10 "$tmp/log" >&2
            failed=1
        fi
    done
done
exit "$failed"
