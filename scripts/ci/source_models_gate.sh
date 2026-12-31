#!/usr/bin/env bash
# ADR-009. Compare user-defined, linked rules with independent Lean counts.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/gate_assert.sh
gate_name source_models
source scripts/lib/resolve_souc.sh
sounio_require_souc
export SOUNIO_STDLIB_PATH=$PWD/stdlib
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH=$tmp
lean4() { "${LEAN_BIN:-lean}" -DwarningAsError=true "$@"; }
version=$(sed 's/.*:v//' formal/lean-toolchain)
[[ $(lean4 --version) == "Lean (version $version,"* ]]
lean4 -o "$tmp/SourceModels.olean" formal/SourceModels.lean | tee "$tmp/audit"
require_nonempty_file "$tmp/audit" "empty Lean report for SourceModels"
reports=$(count_matches "^'SourceModels\." "$tmp/audit")
[[ $reports -eq 9 ]] || gate_fail "expected 9 SourceModels axiom reports, got $reports"
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/audit"; then exit 1; fi
for mod in EvidenceTransport OperationalPayload BuiltinRecord SourceRecord;do
    lean4 -o "$tmp/$mod.olean" "formal/$mod.lean" >"$tmp/$mod.log" || { cat "$tmp/$mod.log";exit 1; }
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/$mod.log";then exit 1;fi
done
require_nonempty_file "$tmp/SourceRecord.log" "empty Lean report for SourceRecord"
reports=$(count_matches "^'SourceRecord\." "$tmp/SourceRecord.log")
[[ $reports -eq 3 ]] || gate_fail "expected 3 SourceRecord axiom reports, got $reports"
printf 'import SourceRecord\n#eval IO.FS.writeFile "reference.evd" SourceRecord.fixture\n' >"$tmp/Reference.lean"
(cd "$tmp" && lean4 Reference.lean)
printf 'import SourceModels\n#eval SourceModels.generate\n' >"$tmp/Generate.lean"
(cd "$tmp" && lean4 Generate.lean)
[[ $(wc -l <"$tmp/expected") == 15949 ]]
src=examples/epistemic/source_models
cp "$src"/{models,main,grid}.sio "$tmp/"
target=()
runner=()
if [[ ${1:-} == --arm64 ]]; then
    target=(--target aarch64-linux)
    runner=(qemu-aarch64)
fi
build() {
    rm -f "$tmp/$1"
    "$SOUC_BIN" build "$tmp/$1.sio" "${target[@]}" -o "$tmp/$1" >"$tmp/log" 2>&1
}
for name in main grid; do
    build "$name" || { tail -15 "$tmp/log"; exit 1; }
    timeout 30 "${runner[@]}" "$tmp/$name" >"$tmp/$name.result"
done
[[ $(cat "$tmp/main.result") == '50 10 150 -2 -1' ]]
cmp "$tmp/expected" "$tmp/grid.result"
echo 'Lean matched 16273 source-model outcomes across two imported models and a six-input pooled rate'

# Dynamic evaluation order, input preflight, guarded division and overflow.
sed '/^fn pair(/,$d' "$src/grid.sio" >"$tmp/check.sio"
cat >>"$tmp/check.sio" <<'SIO'
fn mark(x:i64) -> i64 with IO { print_int(x) x }
fn wide(x:i64,y:i64) -> i64 with Epistemic {
    let t = try_evidence(42,loss,x,y,ceiling: 9223372036854775807)
    resolve_evidence(t,rate,bad_rate)
}
fn main() -> i64 with Epistemic, IO, Panic {
    let a = finite_evidence(42,pooled,1,2,3,4,5,6)
    let b = checked_evidence(42,pooled,1,2,3,4,0,6)
    let c = try_evidence(42,pooled,mark(1),mark(2),mark(3),mark(4),mark(5),mark(6),ceiling: 6)
    print(" ") print_int(combined(a)) print(" ") print_int(combined(b)) print(" ")
    print_int(resolve_evidence(c,combined,bad_pool)) print("\n")
    print_int(wide(9223372036854775,9223372036854775)) print(" ")
    print_int(wide(9223372036854776,9223372036854776)) print(" ")
    print_int(wide(9223372036854776,0)) print(" ")
    print_int(wide(0-1,0)) print("\n")
    0
}
SIO
build check || { tail -15 "$tmp/log"; exit 1; }
timeout 10 "${runner[@]}" "$tmp/check" >"$tmp/check.result"
printf '123456 750 333 750\n1000 -1 -2 -1\n' | cmp - "$tmp/check.result"
echo 'Six inputs evaluated once in order. Premise before overflow and input domain before premise verified'
reject() {
    sed "$1" "$src/main.sio" >"$tmp/invalid.sio"
    if build invalid || [[ -e "$tmp/invalid" ]] || ! grep -Fq "error[E$2]" "$tmp/log"; then
        echo "expected E$2 for $1"; head -14 "$tmp/log"; exit 1
    fi
}
reject 's/rate(baseline)/rate(runs)/' 009
reject 's/42,loss,1,20/43,loss,1,20/' 009
reject 's/loss,Result/batches,Result/' 001
reject 's/loss,Result/loss,Other/' 466
reject 's/42,loss,1,20/42,loss,21,20/' 464
reject 's/42,loss,1,20/42,loss,9223372036854776,9223372036854776,ceiling: 9223372036854775807/' 464
reject 's/42,loss,1,20/42,"loss",1,20/' 464
reject 's/batches,120,12/batches,120,12,0,0/' 468
reject 's/42,loss,missing,scheduled/42,loss,missing/' 468
reject '/let packet/i\    let loss = 7' 468
reject 's/resolve_evidence(packet,rate,failed)/0/' 040
reject '/^    resolve/i\    let again = resolve_evidence(packet,rate,failed)' 039
reject 's/packet,rate,failed/packet,count,failed/' 471
reject 's/FiniteEvidence<loss/FiniteEvidence<unknown_model/' 466
sed -i 's/pub fn loss/fn loss/' "$tmp/models.sio"
reject '' 468
cp "$src/models.sio" "$tmp/"
for declaration in \
    'fn bad(a:i64,b:i64) -> i64 with IO { print_int(a) b }' \
    'fn bad(a:i64,b:i64) -> i64 { if a > b { bad(a-1,b) } else { 0 } }' \
    'fn bad(a:i64,b:i64) -> i64 { again(a,b) } fn again(a:i64,b:i64) -> i64 { bad(b,a) }' \
    'fn bad(a:i64,b:i64) -> i64 with Mut { var x = a x = b x }';do
    reject "1i$declaration
s/42,batches,120,12/42,bad,120,12/" 468
done
echo 'Nineteen invalid model, identity, ownership and call cases rejected without ELF'
# A failing checked call must stop before any output can be published.
sed 's/42,batches,120,12/42,batches,121,12/' "$src/main.sio" >"$tmp/abort.sio"
build abort || { tail -15 "$tmp/log"; exit 1; }
rc=0
timeout 8 "${runner[@]}" "$tmp/abort" >"$tmp/stopped" 2>&1 || rc=$?
[[ $rc == 1 ]]
if grep -q '50 ' "$tmp/stopped";then exit 1;fi
echo "Failed checked model stopped before publication (exit $rc)"

# More than a byte of model identities. Local indices never go on disk.
{
    for ((i=1;i<=257;i++));do
        echo "fn model$i(x:i64) -> i64 { x + $i }"
    done
    echo 'fn main() -> i64 with Epistemic, IO {'
    for ((i=1;i<=257;i++));do
        echo "    let w$i: FiniteEvidence<model$i,S9999999> = finite_evidence(9999999,model$i,1)"
        echo "    print_int(payload_i64(freeze_payload(w$i))) print(\"\\n\")"
    done
    echo '    0'
    echo '}'
} >"$tmp/identity.sio"
build identity || { tail -15 "$tmp/log"; exit 1; }
timeout 15 "${runner[@]}" "$tmp/identity" | cmp - "$tmp/identity.expected"
echo '257 locally indexed models matched Lean'
cp "$src"/{adjust,onto}.sio "$tmp/"
for name in adjust onto;do
    build "$name" || { tail -15 "$tmp/log"; exit 1; }
done
[[ $(timeout 10 "${runner[@]}" "$tmp/adjust") == 44 ]]
[[ $(timeout 10 "${runner[@]}" "$tmp/onto") == 4 ]]
echo 'Negative literal and ontology cohabitation passed'
if [[ ${1:-} == --native ]];then
    # Change only an imported body, preserving its length and signature.
    mkdir "$tmp/rebuild"
    cp "$src"/{models,writer}.sio "$tmp/rebuild/"
    (
        cd "$tmp/rebuild"
        export SOUNIO_MODULE_IR_CACHE_DIR=$PWD/cache SOUNIO_MODULE_IR_CACHE_TRACE=1
        mkdir cache
        for scale in 1000 2000 2000;do
            sed -i "s/missing \\* [12]000/missing * $scale/" models.sio
            rm -f loss.evd writer
            "$SOUC_BIN" build "$PWD/writer.sio" -o "$PWD/writer" >log 2>&1 || { tail -15 log; exit 1; }
            [[ $(timeout 10 ./writer) == $((scale*3/20)) ]]
        done
        grep -q 'module_ir_cache: hit mode=seed' log || { cat log; exit 1; }
    )
    echo 'Imported model body invalidated cached IR and an identical rebuild hit the cache'
fi
cp "$src"/{reader,writer,snapshot}.sio "$tmp/"
for name in reader writer snapshot;do
    build "$name" || { tail -15 "$tmp/log"; exit 1; }
done
mkdir "$tmp/mutable"
(
    cd "$tmp/mutable"
    [[ $(timeout 10 "${runner[@]}" ../snapshot) == 150 ]]
    cmp ../reference.evd loss.evd
    [[ $(timeout 10 "${runner[@]}" ../reader) == '150 150' ]]
)
echo 'The source model, V4 bytes and both consumers retained the first observation'
# Preserve the result at (3,20), changing only an instruction literal.
sed -i 's/missing \* 1000/missing * 1001/' "$tmp/models.sio"
cp "$tmp/reader.sio" "$tmp/changed.sio"
build changed || { tail -15 "$tmp/log"; exit 1; }
(
    cd "$tmp"
    [[ $(timeout 10 "${runner[@]}" ./reader) == '-1 -1' ]]
    [[ $(timeout 10 "${runner[@]}" ./writer) == 150 ]]
    [[ $(timeout 10 "${runner[@]}" ./reader) == '150 150' ]]
    cmp reference.evd loss.evd
    [[ $(timeout 10 "${runner[@]}" ./changed) == '-1 -1' ]]
    [[ $(timeout 10 "${runner[@]}" ./writer) == -1 ]]
)
echo 'Source records matched independent local indices and rejected a changed contract at equal output'

# Check a high-index nominal mismatch and block export as a built-in seal.
sed 's/w257: FiniteEvidence<model257/w257: FiniteEvidence<model1/' "$tmp/identity.sio" >"$tmp/alias.sio"
if build alias || [[ -e "$tmp/alias" ]] || ! grep -Fq 'error[E001]' "$tmp/log";then
    tail -16 "$tmp/log";exit 1
fi
cp "$src/models.sio" "$tmp/"
reject 's/payload_i64(p)/seal_family(p)/' 466

cat >"$tmp/promote.sio" <<'SIO'
use models::loss
fn accept(id:i64,w:FiniteEvidence<loss,RuntimeStudy>) -> i64 with Epistemic {
    if study_id(w) != id { return 0-9 }
    payload_i64(freeze_payload(w))
}
fn failed(id:i64,e:EvidenceFailure<loss,RuntimeStudy>) -> i64 with Epistemic {
    0-failure_code(e)
}
fn main() -> i64 with IO, Panic, Epistemic {
    let w = record_evidence(9999999,loss,"static.evd",3,20)
    let p = freeze_payload(w)
    let q:EvidencePayload<loss,Result,i64,RuntimeStudy> = runtime_payload(p)
    print_int(seal_id(p)) print(" ") print_int(study_id(q)) print(" ")
    print_int(payload_i64(q)) print(" ")
    let a = replay_study(9999999,loss,"static.evd")
    let b = replay_study(9999998,loss,"static.evd")
    print_int(resolve_study(a,accept,failed)) print(" ")
    print_int(resolve_study(b,accept,failed)) print("\n")
    0
}
SIO
build promote || { tail -16 "$tmp/log";exit 1; }
(
    cd "$tmp"
    [[ $(timeout 10 "${runner[@]}" ./promote) == '9999999 9999999 150 150 -1' ]]
)
echo 'High-index mismatch, source projection, static promotion and pinned replay passed'

if [[ ${1:-} == --arm64 ]];then
    "$SOUC_BIN" build "$tmp/reader.sio" -o "$tmp/host_reader" >"$tmp/log" 2>&1
    "$SOUC_BIN" build "$tmp/writer.sio" -o "$tmp/host_writer" >"$tmp/log" 2>&1
    (
        cd "$tmp"
        [[ $(timeout 10 ./host_reader) == '150 150' ]]
        mv loss.evd arm.evd
        [[ $(timeout 10 ./host_writer) == 150 ]]
        cmp arm.evd loss.evd
        [[ $(timeout 10 qemu-aarch64 ./reader) == '150 150' ]]
    )
    echo 'Source records were byte-identical and replayed across both architectures'
fi
