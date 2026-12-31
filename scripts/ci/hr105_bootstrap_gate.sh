#!/usr/bin/env bash
# Differential check for the three raw ELFs produced by the fixed-point job.
# The output directory must be new. Only promote its C++ after checking the
# corresponding strict receipt and Slurm accounting separately.
set -eo pipefail
cd "$(dirname "$0")/../.."
[[ $# == 4 || ( $# == 6 && $5 == --corpus ) ]] || {
    echo "usage: $0 GEN1 GEN2 GEN3 NEW_DIR [--corpus FILE]" >&2
    exit 2
}
gen1=$(realpath "$1")
gen2=$(realpath "$2")
gen3=$(realpath "$3")
out=$(realpath -m "$4")
shift 4
for elf in "$gen1" "$gen2" "$gen3"; do
    [[ -x "$elf" && $(head -c4 "$elf") == $'\177ELF' ]] || {
        echo "expected executable ELF: $elf" >&2
        exit 1
    }
done
[[ ! "$gen1" -ef "$gen2" && ! "$gen2" -ef "$gen3" && ! "$gen1" -ef "$gen3" ]]
cmp "$gen2" "$gen3"
mkdir "$out"
sha256sum "$gen1" "$gen2" "$gen3" > "$out/elf.sha256"
ulimit -Ss 1048576
export SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_MADAROS_NOCACHE=1
bash scripts/ci/madaros_gen1_gen2_ir_parity_gate.sh "$gen1" "$gen2" | tee "$out/parity.log"
grep -qF '[madaros-ir-parity] PASS' "$out/parity.log"
for gen in gen1 gen2; do
    raw=${!gen}
    export MADAROS_RAW_BIN="$raw" SOUNIO_MADAROS_BIN="$raw" SOUNIO_TEST_SOUC_BIN="$raw"
    dir="$out/$gen"
    mkdir "$dir"
    python3 -B scripts/ci/hr105_carriers.py "$raw"
    for top in counter accumulator; do
        src="examples/fpga/hr102_$top.sio"
        # Retain both unmodified emissions, with no testbench in the input tree.
        for route in compile --native-v2-compile; do
            work="$dir/$top/$route"
            mkdir -p "$work"
            cp "$src" "$work/top.sio"
            (cd "$work"; "$raw" "$route" top.sio -t fpga-u250 -o top.cpp) > "$work/log" 2>&1
            grep -qF SIO_FPGA_PERSISTENT_V1_OK "$work/log"
            test -s "$work/top.cpp"
            cmp "$out/gen1/$top/compile/top.cpp" "$work/top.cpp"
        done
        cp "$src" "$dir/$top.sio"
        if [[ $top == accumulator ]]; then
            sed -e 's/use hardware::reversible_f32::{f32_step, F32_QUERY}/const F32_QUERY: i64 = 8589934592/' \
                -e 's/f32_step(/hr9(/g' tests/hardware/hr101_trace.sio >> "$dir/$top.sio"
        fi
        (cd "$dir"; SOUNIO_NV2_IR_TRACE=1 "$raw" build "$top.sio" -o "$top.elf") > "$dir/$top.log" 2>&1
        grep '^NV2_IR' "$dir/$top.log" > "$dir/$top.tr"
        [[ $(wc -l < "$dir/$top.tr") -ge 10 ]]
        cmp "$out/gen1/$top.tr" "$dir/$top.tr"
    done
    "$dir/counter.elf" | grep -Fx HR102_COUNTER_PASS
    python3 -B scripts/ci/hr101_replay.py "$dir/accumulator.elf" "$@"
    for gate in hr101_explicit_state hr102_persistent hr103_persistent_hls hr104_session; do
        bash "scripts/ci/${gate}_gate.sh" "$@" > "$dir/$gate.log" 2>&1
        grep -F HR101_REPLAY_PASS "$dir/$gate.log"
        if [[ $# == 2 ]]; then
            grep -F 'HR101_CORPUS_PASS queries=3209 events=1061170' "$dir/$gate.log"
        fi
    done
    grep -F HR102_PERSISTENT_PASS "$dir/hr102_persistent.log"
    grep -F HR103_HLS_PASS "$dir/hr103_persistent_hls.log"
    grep -F HR104_SESSION_PASS "$dir/hr104_session.log"
    for gate in hr63_reversible_batch adr037_fpga_u250_reversible_hls adr044_spatial_reproducible_fpga \
                adr047_triad_integrity adr048_zero_axiom_dot_syndrome adr049_epistemic_silicon_triad; do
        bash "scripts/ci/${gate}_gate.sh" --require-pass > "$dir/$gate.log" 2>&1
        grep -E '(_GATE_OK:|_GATE_PASS|HR63_REVERSIBLE_BATCH_PASS)' "$dir/$gate.log"
    done
    for src in examples/fpga/adr037*.sio examples/fpga/adr04{4,7,8,9}*.sio; do
        name=$(basename "$src" .sio)
        "$raw" compile "$src" -t fpga-u250 -o "$dir/$name.cpp" > "$dir/$name.log" 2>&1
        if grep -qF SIO_FPGA_PERSISTENT_V1_OK "$dir/$name.log"; then
            echo "unexpected persistent dispatch for $src" >&2
            exit 1
        fi
        test -s "$dir/$name.cpp"
        cmp "$out/gen1/$name.cpp" "$dir/$name.cpp"
    done
done
sha256sum "$out/gen2/accumulator/compile/top.cpp" > "$out/candidate.sha256"
echo HR105_BOOTSTRAP_PASS
