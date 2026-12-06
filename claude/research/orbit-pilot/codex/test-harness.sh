#!/usr/bin/env bash
# Exercise the actual worker functions without Slurm or compiler bootstrapping.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
r=$work/r; mkdir "$r" "$work/tree"; cd "$work/tree"
base=''; arm=fixture; worst=0
source <(sed -n '/^note_rc() /p; /^sha() /p; /^bounded() {/,/^}/p; /^run_corpus() {/,/^}/p' "$d/arm.template")
record() { echo "$1" >>"$r/tags"; }
cat > "$work/compiler" <<'SH'
#!/usr/bin/env bash
set -eu
case "$2" in
 good.sio) echo 'echo MARK; echo diag >&2' ;;
 bad.sio) echo 'echo MARK >&2' ;;
 timeout.sio) echo 'sleep 5' ;;
 rc124.sio) echo 'exit 124' ;;
 reject.sio) exit 3 ;;
esac | { printf '#!/bin/bash\n'; cat; } >"$3"
SH
# Propagate a failing left side of the mock compiler pipeline.
sed -i '2a set -o pipefail' "$work/compiler"
chmod +x "$work/compiler"
printf '%s\n' good.sio bad.sio timeout.sio rc124.sio reject.sio >"$work/corpus"
while read -r p; do printf '%s\n' '//@ timeout: 1' '//@ expect-stdout: MARK' >"$p"; done <"$work/corpus"
run_corpus 1 "$work/compiler"
[[ $(cat "$r/tags") == r-fixture-corpus-1-3-1 && $worst == 124 ]]
[[ $(awk '$2=="censored"{print $1}' "$r/g1.corpus") == timeout.sio ]]
[[ $(cat "$r/corpus-gen1/bad/run.stderr") == MARK && ! -s $r/corpus-gen1/bad/run.stdout ]]
[[ $(cat "$r/corpus-gen1/rc124/run.status") == 'exit 124' ]]
[[ $(cat "$r/corpus-gen1/timeout/run.status") == 'censored 124' ]]
awk -v kind=corpus -f "$d/compare.awk" "$r/g1.corpus" "$r/g1.corpus" >"$work/delta"
[[ $(cat "$work/delta") == $'timeout.sio\tcensored' ]]
awk -v kind=table -f "$d/compare.awk" "$d/evidence/cpp.table" "$d/evidence/sio.table" >"$work/delta"
[[ ! -s $work/delta ]]
echo 'Timeout vs child rc124, separate streams, marker rejection, compile failure, accounting tag, worst rc and paired comparisons passed.'
# Hand-calculated cases for the prediction report.
base=$work/base; mkdir "$base" "$work/pred"
echo bad.sio >"$work/tc"
for g in {1..7}; do
    echo h >"$work/pred/g$g.sha256"
    echo table >"$work/pred/g$g.table"
    : >"$work/pred/g$g.fnchanged"
    : >"$work/pred/g$g.adjacent"
    : >"$work/pred/g$g.corpus-delta"
    printf '%s\n' 'good.sio pass' 'bad.sio pass' >"$base/g$g.corpus"
    printf '%s\n' 'good.sio pass' 'bad.sio fail' >"$work/pred/g$g.corpus"
done
for a in M0 M1 M2 M3; do
    bash "$d/judge.sh" "$a" "$work/pred" "$base" "$work/tc" >"$work/judgement"
    grep -q 'consistent' "$work/judgement"
    ! grep -Eq 'refuted|unknown($| )' "$work/judgement"
done
cp "$base/g1.corpus" "$work/pred/g1.corpus"
echo changed >"$work/pred/g3.sha256"
bash "$d/judge.sh" M4 "$work/pred" "$base" "$work/tc" >"$work/judgement"
grep -q '^P5 consistent .*paired_new_gen2_fail=1' "$work/judgement"
echo 'bad.sio censored' >"$work/pred/g3.corpus-delta"
echo h >"$work/pred/g3.sha256"
bash "$d/judge.sh" M3 "$work/pred" "$base" "$work/tc" >"$work/judgement"
grep -q '^P4 gen3 unknown ' "$work/judgement"
echo 'Five analytical judgement paths and a censored comparison passed fixture checks.'
