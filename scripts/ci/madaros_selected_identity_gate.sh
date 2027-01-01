#!/usr/bin/env bash
# The workflow supplies the Madaros built from this tree. Never fall back to
# a prebuilt compiler that does not implement the witness.
set -euo pipefail
cd "$(dirname "$0")/../.."
raw=${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to the current source compiler}
export SOUNIO_STDLIB_PATH=$PWD/stdlib
ulimit -s 1048576
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fixtures=tests/multimodule/private_fn_identity/selected
run() {
    timeout 120 "$raw" "$@" >"$work/log" 2>&1 || { cat "$work/log"; exit 1; }
}
run --native-compile self-hosted/test_selected_identity.sio -o "$work/ledger"
"$work/ledger" > "$work/neg"
grep -Fx P2_LEDGER_NEGATIVES_PASS "$work/neg"
if grep -Eq "P2_CALL|P2_VERIFIED" "$work/neg"; then exit 1; fi
export SOUNIO_SELECTED_TRACE=1
for kind in direct nested; do
    printf 'P2_SELECTED_%s_OUTPUT_PASS\n' "${kind^^}" >"$work/expect"
    n=4
    if [[ $kind == nested ]]; then n=8; fi
    for order in main reverse; do
        src="$fixtures/$kind/$order.sio"
        for mode in default optimized; do
            flags=()
            if [[ $mode == optimized ]]; then flags=(-O); fi
            echo "$kind $order $mode"
            run --check "$src" "${flags[@]}"
            grep -Fx 'check: OK' "$work/log"
            for repeat in 1 2; do
                exe="$work/test$repeat"
                run --native-compile "$src" -o "$exe" "${flags[@]}"
                grep -E '^P2_' "$work/log" || { cat "$work/log"; exit 1; }
                grep -Fxq "P2_VERIFIED count=$n" "$work/log"
                if grep -q P2_INCOMPLETE "$work/log"; then exit 1; fi
                awk -v n="$n" '
                    /^P2_CALL / {
                        for(i=2;i<=NF;i++) { split($i,p,"="); v[p[1]]=p[2] }
                        owners[v["owner"]]=1
                        decls[v["decl"]]=1
                        slots[v["slot"]]=1
                        targets[v["target"]]=1
                        instances[v["instance"]]=1
                        sites[v["site"]]=1
                        calls[v["occurrence"]]=1
                        results[v["caller"],v["result"]]=1
                        rows++
                    }
                    END { exit !(rows==n && length(owners)==2 && length(decls)==2 &&
                        length(slots)==4 && length(targets)==4 && length(instances)==4 &&
                        length(sites)==n && length(calls)==n && length(results)==n) }
                ' "$work/log"
                # Linux x86-64 ELF, little endian. Workers have coreutils
                # but may lack binutils. The kernel also loads it below.
                [[ $(od -An -tx1 -N6 "$exe" | tr -d ' ') == 7f454c460201 ]]
                [[ $(od -An -tx1 -j18 -N2 "$exe" | tr -d ' ') == 3e00 ]]
                timeout 10 "$exe" >"$work/out" 2>"$work/err"
                test ! -s "$work/err"
                cmp "$work/expect" "$work/out"
            done
            cmp "$work/test1" "$work/test2"
        done
    done
done
run --native-compile "$fixtures/direct/indirect.sio" -o "$work/indirect"
grep -Fx 'P2_INCOMPLETE reason=8' "$work/log"
if grep -q P2_VERIFIED "$work/log"; then exit 1; fi
# The knowledge bridge can leave empty stubs. Even when native emission
# refuses those stubs, the preceding IR witness must reject reassignment.
check_ir() {
    local src=$1 expected=$2 rc=0
    timeout 120 "$raw" --native-compile "$src" -o "$work/probe" >"$work/log" 2>&1 || rc=$?
    if (( rc != 0 )); then
        [[ $rc == 1 && $src == "$fixtures/direct/bridge.sio" ]] || { cat "$work/log"; exit 1; }
        grep -Fxq 'NATIVE_REFUSAL_SUMMARY empty_stub_ud2=2' "$work/log"
        grep -Fxq "Error: Failed to write native binary to $work/probe rc=12" "$work/log"
    fi
    grep -Fx "$expected" "$work/log" || { cat "$work/log"; exit 1; }
    [[ $(grep -Ec '^P2_(VERIFIED|INCOMPLETE)' "$work/log") == 1 ]]
}
check_ir "$fixtures/direct/bridge.sio" 'P2_INCOMPLETE reason=8'
cp -R "$fixtures/direct" "$work/method"
cat > "$work/method/pfi_a.sio" <<'SIO'
fn select<T>(a: T, b: T) -> T { a }
struct Picker { id: i64 }
impl Picker {
    fn pick(self) -> i64 { select::<i64>(17, 24) }
}
pub fn pick_a_int() -> i64 { let p = Picker { id: 1 } p.pick() }
pub fn pick_a_bool() -> bool { select::<bool>(true, false) }
SIO
check_ir "$work/method/main.sio" 'P2_VERIFIED count=4'
cp -R "$fixtures/direct" "$work/shadow"
echo 'fn unrelated(select: i64) -> i64 { select }' >> "$work/shadow/pfi_a.sio"
check_ir "$work/shadow/main.sio" 'P2_INCOMPLETE reason=4'
cp -R "$fixtures/single" "$work/dead"
cat >> "$work/dead/pfi_a.sio" <<'SIO'
fn unused() -> i64 { select::<i64>(1, 2) }
fn parked<T>(x: T) -> i64 { select::<i64>(1, 2) }
SIO
check_ir "$work/dead/main.sio" 'P2_VERIFIED count=2'
run --native-compile "$fixtures/single/main.sio" -o "$work/single" -O
grep -Fx 'P2_VERIFIED count=2' "$work/log"
if grep -q P2_INCOMPLETE "$work/log"; then exit 1; fi
chmod u+x "$work/single"
timeout 10 "$work/single"
echo MADAROS_SELECTED_IDENTITY_OK
