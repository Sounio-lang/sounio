#!/usr/bin/env bash
# Exercise the real inventory, dispatch, and baseline comparison using a compiler
# that rejects each fixture. No native compiler or platform runner is needed.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
fixture=$(mktemp -d)
trap 'rm -rf "$fixture"' EXIT
cd "$fixture"
mkdir -p scripts/ci tests/run-pass
gate=scripts/ci/madaros_corpus_regression_gate.sh
cp "$root/$gate" "$gate"
for name in a b c d e f g h i; do
    printf 'fn main() -> i32 { return 0 }\n' > "tests/run-pass/$name.sio"
    printf '%s.sio compile\n' "$name" >> tests/madaros_corpus_baseline.txt
done
printf '//@ ignore\nfn main() -> i32 { return 0 }\n' > tests/run-pass/ignored.sio
printf 'fn library() -> i32 { return 0 }\n' > tests/run-pass/library.sio
cat > compiler <<'COMPILER'
#!/usr/bin/env bash
[[ "$1" != --version ]] || { echo fixture; exit 0; }
echo "${2##*/}" >> "$SEEN"
if [[ ${2##*/} == negative.sio ]]; then
    echo "error[${DIAG:-E266}] in main" >&2
    if [[ ${WRITE_ELF:-0} == 1 ]]; then touch "$4"; fi
    exit "${NEG_RC:-1}"
fi
if [[ ${PROGRAM_OUT+x} && ${2##*/} == a.sio ]]; then
    printf '%s\n' "$DECOY"
    cat > "$4" <<'PROGRAM'
#!/bin/sh
printf '%s\n' "$DECOY" >&2
printf '%s' "$PROGRAM_OUT"
exit "${PROGRAM_RC:-0}"
PROGRAM
    exit 0
fi
if [[ ${LARGE_STDOUT:-0} == 1 && ${2##*/} == a.sio ]]; then
    printf '%s\n' '#!/bin/sh' "head -c 150000 /dev/zero | tr '\\0' X" > "$4"
    exit 0
fi
exit "${COMPILE_STATUS:-1}"
COMPILER
chmod +x compiler
export SOUNIO_MADAROS_CORPUS_BIN="$PWD/compiler" SOUNIO_TEST_JOBS=2
export SOUNIO_MADAROS_CORPUS_STACK_KB="$(ulimit -s)" SEEN="$PWD/seen"
run_shard() {
    SOUNIO_MADAROS_CORPUS_SHARD="$1" SOUNIO_MADAROS_CORPUS_SHARDS="$2" bash "$gate"
}
bash "$gate" > all.log
sort seen > expected
[[ $(wc -l < expected) -eq 9 ]]
: > seen
for shard in {0..7}; do
    run_shard "$shard" 8 > "shard-$shard.log"
    grep -q '0 newly fixed' "shard-$shard.log"
done
sort seen > actual
cmp expected actual
reject() {
    local reason=$1
    shift
    if "$@" > refusal.log 2>&1; then echo "unexpected success: $*" >&2; exit 1; fi
    grep -Fq -- "$reason" refusal.log || { cat refusal.log >&2; exit 1; }
}
reject 'invalid shard' run_shard 8 8
reject 'invalid shard' run_shard 0 0
SOUNIO_MADAROS_CORPUS_SHARDS=8 reject 'set both shard index and count' bash "$gate"
cp tests/madaros_corpus_baseline.txt baseline.before
SOUNIO_MADAROS_CORPUS_REFRESH=1 reject 'full corpus' run_shard 0 8
cmp baseline.before tests/madaros_corpus_baseline.txt
COMPILE_STATUS=137 reject 'killed mid-run' run_shard 0 8
sed '/^a.sio /d' baseline.before > tests/madaros_corpus_baseline.txt
reject 'a.sio compile' run_shard 0 8
printf '//@ expect-stdout: REQUIRED_MARKER\n' >> tests/run-pass/a.sio
LARGE_STDOUT=1 out=inherited reject 'a.sio stdout' run_shard 0 8
# Neither compiler output nor program stderr can supply missing markers.
cat >> tests/run-pass/a.sio <<'MARKERS'
//@ expect-stdout-contains: -[a].*
//@ expect-stdout:  second
//@ expect-stdout-contains: last
MARKERS
export DECOY=$'REQUIRED_MARKER\n-[a].*\n second\nlast'
PROGRAM_OUT=$'prefix last suffix\n second\n-[a].* REQUIRED_MARKER!' run_shard 0 8 > complete.log
PROGRAM_OUT='' reject 'a.sio stdout' run_shard 0 8
[[ $(grep -c '^    - a.sio stdout$' refusal.log) == 1 ]]
PROGRAM_OUT='REQUIRED_MARKER -abc  second last' reject 'missing stdout: -[a].*' run_shard 0 8
PROGRAM_OUT=$'REQUIRED_MARKER -[a].*\nsecond last' reject 'missing stdout:  second' run_shard 0 8
PROGRAM_OUT='REQUIRED_MARKER -[a].*  second' reject 'missing stdout: last' run_shard 0 8
PROGRAM_OUT="$DECOY" PROGRAM_RC=7 reject 'a.sio run' run_shard 0 8
cat > tests/run-pass/a.sio <<'CONTAINS'
//@ expect-stdout-contains: first
//@ expect-stdout-contains: last
fn main() -> i32 { return 0 }
CONTAINS
PROGRAM_OUT='first' reject 'missing stdout: last' run_shard 0 8
PROGRAM_OUT='last first' run_shard 0 8 > contains.log
unset DECOY
# Refresh requires a complete CI job on main, and can only shrink the measured baseline.
git init -q
git add "$gate" tests
git -c user.name=Fixture -c user.email=fixture@example.invalid commit -qm fixture
sha=$(git rev-parse HEAD)
refresh() {
    GITHUB_ACTIONS=true GITHUB_REF="${REF:-refs/heads/main}" \
      GITHUB_SHA="${SHA:-$sha}" GITHUB_EVENT_NAME="${EVENT:-schedule}" \
      SOUNIO_MADAROS_CORPUS_REFRESH=1 bash "$gate"
}
cp baseline.before tests/madaros_corpus_baseline.txt
SOUNIO_MADAROS_CORPUS_REFRESH=1 GITHUB_ACTIONS=false reject 'main CI job' bash "$gate"
REF=refs/heads/feature reject 'main CI job' refresh
EVENT=pull_request reject 'main CI job' refresh
SHA=wrong reject 'checkout does not match' refresh
cmp baseline.before tests/madaros_corpus_baseline.txt
COMPILE_STATUS=137 reject 'killed mid-run' refresh
cmp baseline.before tests/madaros_corpus_baseline.txt
sed '/^a.sio /d' baseline.before > tests/madaros_corpus_baseline.txt
cp tests/madaros_corpus_baseline.txt baseline.regression
reject 'regression under the modular Madaros compiler' refresh
cmp baseline.regression tests/madaros_corpus_baseline.txt
cp baseline.before tests/madaros_corpus_baseline.txt
printf 'fn main() -> i32 { return 0 }\n' > tests/run-pass/a.sio
# The known failure of b remains unmeasured when it declares a required feature.
printf '//@ requires: gpu\nfn main() -> i32 { return 0 }\n' > tests/run-pass/b.sio
LARGE_STDOUT=1 refresh > refresh.log
grep -Fq 'baseline refreshed' refresh.log
if grep -Fxq 'a.sio compile' tests/madaros_corpus_baseline.txt; then
    echo "refresh did not remove the measured fixed entry" >&2; exit 1
fi
grep -Fxq 'b.sio compile' tests/madaros_corpus_baseline.txt
grep -Fq "$sha" tests/madaros_corpus_baseline.txt
# A pinned negative stays in the inventory. Require its exact diagnostic,
# the ordinary refusal exit and no output artifact.
cp baseline.before tests/madaros_corpus_baseline.txt
cat > tests/run-pass/negative.sio <<'NEG'
//@ compile-fail
//@ error-pattern-madaros: [E266]
fn main() {}
NEG
digest=$(sha256sum tests/run-pass/negative.sio | cut -d' ' -f1)
printf '{"negative":"%s"}\n' "$digest" > tests/engine_parity_controls.json
bash "$gate" > negative.log
grep -Fxq 'negative.sio' seen
DIAG=E267 reject 'invalid refusal' bash "$gate"
NEG_RC=0 reject 'invalid refusal' bash "$gate"
NEG_RC=139 reject 'invalid refusal' bash "$gate"
WRITE_ELF=1 reject 'invalid refusal' bash "$gate"
echo '// changed' >> tests/run-pass/negative.sio
reject 'invalid refusal' bash "$gate"
echo MADAROS_CORPUS_SHARD_SELFTEST_OK
