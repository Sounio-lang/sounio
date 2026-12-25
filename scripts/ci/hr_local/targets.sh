#!/bin/bash
# Run at the repository root with a rebuilt Madaros and a fresh scratch path.
set -euo pipefail
ulimit -c 0
ulimit -s 1048576
export MADAROS_STACK_KB=1048576 SOUNIO_STDLIB_PATH="$PWD/stdlib"
mkdir "$1"
out=$(realpath "$1")
cat > "$out/step.sio" <<'SIO'
reversible fn shift_row(row: &![i64; 16], delta: i64) with Mut {
    row[3] += delta
}
SIO
for dir in fwd inv; do
    ./bin/souc compile "$out/step.sio" -t "fpga-u250-resident-$dir" \
        -o "$out/$dir.cpp" > "$out/$dir.log" 2>&1
    grep -Fx "SIO_FPGA_RESIDENT_OK $dir" "$out/$dir.log"
    grep -F "extern \"C\" void hr16_$dir(" "$out/$dir.cpp"
    grep -F 'D = 16, W = 17, MAX_ROWS = 2048' "$out/$dir.cpp"
done
grep -F 'shift_row(s, input[16][i]);' "$out/fwd.cpp"
grep -F 'shift_row__rev_inv(s, input[16][i]);' "$out/inv.cpp"
# Direct compiler users do not get the launcher's output cleanup.
# Root can overwrite mode 0444, so only exercise an actually unwritable file.
if [[ ${SOUNIO_REQUIRE_COMMITTED_MADAROS:-0} == 1 ]]; then
    sed 's/row\[3\]/row[4]/g' "$out/fwd.cpp" > "$out/stale.cpp"
    chmod 444 "$out/stale.cpp"
    if [[ ! -w "$out/stale.cpp" ]]; then
        if ./bin/madaros-linux-x86_64 compile "$out/step.sio" -t fpga-u250-resident-fwd \
            -o "$out/stale.cpp" > "$out/stale.log" 2>&1; then
            echo "accepted stale kernel" >&2
            exit 1
        fi
        grep -F 'SIO_FPGA_RESIDENT_FAIL: output differs' "$out/stale.log"
    fi
fi
# Operations touching either outer brace must survive both passes.
grep -F '__sio_rev_add(row[3], delta);' "$out/fwd.cpp"
grep -F '__sio_rev_sub(row[3], delta);' "$out/fwd.cpp"
tr '\n' ' ' < "$out/step.sio" > "$out/compact.sio"
cat > "$out/edges.sio" <<'SIO'
/* ignored
@pipeline(ii = 1)
/* nested */
reversible fn disabled(row: &![i64; 16]) with Mut { row[2] += 1 }
*/
reversible fn shift_row(row: &![i64; 16], delta: i64) with Mut { row[3] += /* ignored */ delta
}
SIO
sed '2{N;s/\n/ /;}' "$out/step.sio" > "$out/closing.sio"
for form in compact edges closing; do
    ./bin/souc compile "$out/$form.sio" -t fpga-u250-resident-fwd \
        -o "$out/$form.cpp" > "$out/$form.log" 2>&1
    cmp "$out/fwd.cpp" "$out/$form.cpp"
done
reject() {
    local name=$1
    shift
    if ./bin/souc compile "$out/$name.sio" -t fpga-u250-resident-fwd -o "$out/$name.cpp" "$@" >"$out/$name.log" 2>&1; then
        echo "accepted invalid $name" >&2
        exit 1
    fi
    test ! -e "$out/$name.cpp"
    case "$name" in
        mut) grep -F 'error[E267]' "$out/$name.log" ;;
        storage) grep -F 'error[E426]' "$out/$name.log" ;;
        *) grep -F 'SIO_FPGA_RESIDENT_FAIL:' "$out/$name.log" ;;
    esac
}
sed 's/i64; 16/i64; 8/' "$out/step.sio" > "$out/width.sio"
sed 's/delta: i64/delta: i64, other: bool/' "$out/step.sio" > "$out/type.sio"
sed 's/\&!/\&/' "$out/step.sio" > "$out/mut.sio"
sed 's/reversible fn/fn/' "$out/step.sio" > "$out/ordinary.sio"
sed 's/i64; 16/i64; 32/;s/delta: i64/delta: i64, b: i64, c: i64/' "$out/step.sio" > "$out/banks.sio"
{ cat "$out/step.sio"; sed 's/shift_row/second_row/' "$out/step.sio"; } > "$out/multiple.sio"
{ echo '@pipeline(ii = 1)'; cat "$out/step.sio"; } > "$out/spatial.sio"
cp "$out/step.sio" "$out/cert.sio"
cp examples/fpga/hr102_counter.sio "$out/storage.sio"
for case_name in width type mut ordinary banks multiple spatial storage; do reject "$case_name"; done
reject cert --emit-lean-cert "$out/cert.lean"
test ! -e "$out/cert.lean"
if ./bin/souc compile "$out/step.sio" -t fpga-u250-resident-typo -o "$out/bad.cpp" > "$out/bad.log" 2>&1; then exit 1; fi
test ! -e "$out/bad.cpp"
grep -F 'SIO_FPGA_RESIDENT_FAIL: expected fpga-u250-resident-fwd' "$out/bad.log"
./bin/souc compile examples/fpga/hr102_counter.sio -t fpga-u250 -o "$out/persistent.cpp" >"$out/persistent.log" 2>&1
grep SIO_FPGA_PERSISTENT_V1_OK "$out/persistent.log"
echo HR_NATIVE_TARGETS_PASS
