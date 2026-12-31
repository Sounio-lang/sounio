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

# Madaros pre-widens Knowledge before checking a loop. The new type entry
# must keep the original storage scope, including for a real local shadow.
cat > "$tmp/global_loop.sio" <<'SIO'
var reading: Knowledge<f64> = measure(1.0, uncertainty: 0.1)
fn change() {
    var n = 0
    while n < 1 {
        reading = measure(2.0, uncertainty: 0.1)
        n = n + 1
    }
}
fn main() {}
SIO
sed 's/change() {/change() with Mut {/' "$tmp/global_loop.sio" > "$tmp/allowed_loop.sio"
sed '/fn change() {/a\
    var reading: Knowledge<f64> = measure(3.0, uncertainty: 0.1)
' "$tmp/global_loop.sio" > "$tmp/shadow_loop.sio"
cat > "$tmp/muon.sio" <<'SIO'
use particle_physics::three_body::{muon_lifetime_ep}
fn main() with Mut, Div, Panic { let x = muon_lifetime_ep() }
SIO
cat > "$tmp/higgs.sio" <<'SIO'
use particle_physics::higgs_production::{gg_higgs_hadronic_cross_section_ep}
fn main() with Mut, Div, Panic { let x = gg_higgs_hadronic_cross_section_ep(125.0, 13000.0) }
SIO

failed=0
for engine in madaros lean_single; do
    export SOUNIO_SOUC_ENGINE="$engine"
    cases=(tests/run-pass/d35_local_reassignment_is_pure.sio \
               tests/compile-fail/d35_{exclusive_slice,global_projection,global_scalar}_requires_mut.sio \
               tests/compile-fail/global_write_still_requires_mut_issue_2834.sio \
               tests/compile-fail/excl_ref_write_still_requires_mut_issue_2834.sio \
               "$tmp"/{imported_store,permitted_store,caller}.sio)
    if [[ $engine == madaros ]]; then
        cases+=("$tmp"/{global_loop,allowed_loop,shadow_loop,muon,higgs}.sio)
    fi
    for src in "${cases[@]}"; do
        file=$src
        if [[ $engine == lean_single && $src == tests/compile-fail/d35_* ]]; then
            # Isolate E035 on global writes. Test local shadowing verbatim.
            file="$tmp/${src##*/}"
            sed 's/d35_counter += /d35_counter = d35_counter + /' "$src" > "$file"
        fi
        result=FAIL
        if [[ $src == tests/run-pass/* ]]; then
            if "$SOUC_BIN" run "$file" >"$tmp/log" 2>&1 && grep -Fxq D35_LOCAL_REASSIGNMENT_OK "$tmp/log"; then
                result=PASS
            fi
        elif [[ $src == "$tmp/permitted_store.sio" || $src == "$tmp/allowed_loop.sio" ||
                $src == "$tmp/shadow_loop.sio" || $src == "$tmp/muon.sio" || $src == "$tmp/higgs.sio" ]]; then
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
