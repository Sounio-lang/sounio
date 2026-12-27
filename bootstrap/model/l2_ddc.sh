#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
action=${1:?prepare or verify}
packet=$(realpath -m "${2:?packet}")
sha() { sha256sum -- "$1" | cut -d' ' -f1; }
# The live compiler imports the ontology AST and classifier. Stage their
# transitive source closure explicitly, including on a disconnected worker.
modules=(self-hosted/parser/ast.sio self-hosted/check/owl_el.sio
         self-hosted/lexer/span.sio self-hosted/io/env.sio)
names=(seed.elf lean_single.sio l1-0.spb l1.spb l2.spb X.elf ddc-sio ddc-cpp l2_ddc.sh
       standalone.sio standalone.elf "${modules[@]}")
copy_modules() {
    local src=$1 dst=$2 m
    for m in "${modules[@]}"; do
        install -D -m 644 "$src/$m" "$dst/$m"
    done
}
check_imports() {
    # A new transitive import must be part of the hashed packet too.
    awk '$1 == "import:" {print $2}' "$1" | sort | cmp - <(printf '%s\n' "${modules[@]}" | sort)
}
if [[ $action == prepare ]]; then
    root=$(git -C "$here" rev-parse --show-toplevel)
    seed=$root/bin/souc-lean-single-x86_64
    receipt=$seed.SeedReceipt.json
    [[ $# == 2 || $# == 6 ]] || exit 2
    shift 2
    while (($#)); do
        case $1 in
            --seed) seed=$2 ;;
            --seed-receipt) receipt=$2 ;;
            *) exit 2 ;;
        esac
        shift 2
    done
    [[ $(sha "$seed") == "$(jq -er .output_seed.sha256 "$receipt")" ]]
    [[ $(stat -c%s "$seed") == "$(jq -er .output_seed.bytes "$receipt")" ]]
    mkdir "$packet"
    source "$here/l2_bootstrap.sh"
    build_l2 "$packet" > "$packet/build.log" 2> "$packet/build.stderr"
    test ! -s "$packet/build.stderr"
    cp "$root/self-hosted/compiler/lean_single.sio" "$packet/lean_single.sio"
    cp "$seed" "$packet/seed.elf"
    # L2 accepts a single translation unit. Build the last standalone
    # frontend from source (7fb5dca1eb), independently of any seed ELF.
    # Pin both the input and the reproduced historical fixed point.
    gzip -dc "$here/l2-corpus/standalone.sio.gz" > "$packet/standalone.sio"
    [[ $(sha "$packet/standalone.sio") == c7421a39bfd7622d11816bc1829ac5c8c1d460ae6d50c7c453cb2e39305eb0ff ]]
    for x in standalone.elf standalone-repeat.elf; do
        timeout 180 "$here/sporos_vm" "$packet/l2.spb" "${MSIZE:-268435456}" < "$packet/standalone.sio" > "$packet/$x" 2> "$packet/$x.stderr"
        test ! -s "$packet/$x.stderr"
    done
    cmp "$packet"/{standalone,standalone-repeat}.elf
    copy_modules "$root" "$packet"
    (
        cd "$packet"
        export SOUNIO_STDLIB_PATH="$PWD/stdlib"
        chmod u+x standalone.elf
        timeout 180 ./standalone.elf standalone.sio historical.elf > historical.log
        [[ $(sha historical.elf) == 672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830 ]]
        for x in X.elf repeat.elf; do
            timeout 180 ./standalone.elf lean_single.sio "$x" > "$x.log" 2> "$x.stderr"
            test ! -s "$x.stderr"
            check_imports "$x.log"
        done
    )
    cmp "$packet"/{X,repeat}.elf
    test "$(sha "$packet/X.elf")" != "$(sha "$packet/seed.elf")"
    source "$root/scripts/lib/resolve_souc.sh"
    sounio_require_souc
    SOUNIO_SOUC_ENGINE=madaros "$SOUC_BIN" compile "$here/l2_ddc.sio" -o "$packet/ddc-sio"
    "${CXX:-c++}" -std=c++23 -O2 "$here/l2_ddc.cpp" -o "$packet/ddc-cpp"
    cp "$here/l2_ddc.sh" "$packet/"
    (cd "$packet" && sha256sum "${names[@]}" > SHA256SUMS)
    jq -Rn --arg head "$(git -C "$root" rev-parse HEAD)" \
        --arg source "$(jq -er .source.sha256 "$receipt")" --argjson memory "${MSIZE:-268435456}" \
        '{checkout_head:$head, reference_recorded_source_sha256:$source, spr1_memory_bytes:$memory,
          input_sha256:([inputs | capture("^(?<hash>[a-f0-9]{64})  (?<file>.+)$") |
                         {key:.file,value:.hash}] | from_entries)}' < "$packet/SHA256SUMS" > "$packet/inputs.json"
    echo "SPOROS_DDC_PREPARED $packet"
    exit 0
fi
[[ $action == verify && $# == 3 ]]
work=$(realpath -m "$3")
mkdir "$work"
(cd "$packet" && sha256sum "${names[@]}") | cmp - "$packet/SHA256SUMS"
for name in "${names[@]}"; do
    [[ $(sha "$packet/$name") == "$(jq -er --arg name "$name" '.input_sha256[$name]' "$packet/inputs.json")" ]]
done
cmp "$0" "$packet/l2_ddc.sh"
copy_modules "$packet" "$work"
cd "$work"
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
cp "$packet"/{X.elf,seed.elf,lean_single.sio} .
chmod u+x X.elf seed.elf
compile() {
    local compiler=$1 label=$2
    shift 2
    test ! -e compiler.elf
    timeout 180 "./$compiler.elf" lean_single.sio compiler.elf "$@" > "$label.log" 2> "$label.stderr"
    check_imports "$label.log"
    test "$(od -An -tx1 -N4 compiler.elf | tr -d ' ')" = 7f454c46
    mv compiler.elf "$label.elf"
    chmod u+x "$label.elf"
    sha "$label.elf" >> chain
}
sha seed.elf > chain
sha X.elf >> chain
compile seed reference
prev=X
for gen in {2..7}; do
    label=gen$gen
    compile "$prev" "$label"
    compile "$prev" "$label-map" --debug-fn-map
    cmp reference.elf "$label.elf"
    cmp "$label.elf" "$label-map.elf"
    log=$label-map.log
    # Emit the declared count, then (offset,index,name) sorted as in FN_OFF order.
    sed -nE 's/^compile: fns=([0-9]+)\b.*/\1/p' "$log" > "$label.rows"
    [[ $(wc -l < "$label.rows") == 1 ]]
    sed -nE 's/^fnmap fn=([0-9]+) off=(-?[0-9]+) name=(.*)$/\2\t\1\t\3/p' "$log" |
        sort -t $'\t' -k1,1n -k2,2n | tr '\t' '\n' >> "$label.rows"
    head -c 4096 "$label.elf" | od -An -v -tx1 | tr -d ' \n' > header.hex
    "$packet/ddc-sio" "$label.elf" "$label.rows" header.hex > "$label.sio.tsv"
    "$packet/ddc-cpp" "$label.elf" "$label.rows" > "$label.cpp.tsv"
    cmp "$label.sio.tsv" "$label.cpp.tsv"
    cmp gen2.sio.tsv "$label.sio.tsv"
    prev=$label
    echo "$label $(sha "$label.elf")"
done
"$packet/ddc-sio" chain
"$packet/ddc-cpp" chain
# An omitted generation leaves both instruments without enough observations.
head -n -1 chain > incomplete.chain
for checker in ddc-sio ddc-cpp; do
    control_rc=0
    "$packet/$checker" incomplete.chain > "$checker-control.log" 2> "$checker-control.stderr" || control_rc=$?
    [[ $control_rc == 1 ]]
done
printf 'function_index\tname\tcode_offset\tsize_bytes\tsha256_gen2_to_gen7\n' > function-intervals.tsv
while IFS=$'\t' read -r id name start size offset; do
    hash=$(dd if=reference.elf iflag=skip_bytes,count_bytes skip="$offset" count="$size" status=none | sha256sum)
    printf '%s\t%s\t%s\t%s\t%s\n' "$id" "$name" "$start" "$size" "${hash%% *}"
done < <(sed '$d' gen2.sio.tsv) >> function-intervals.tsv
IFS=$'\t' read -r tag prefix suffix < <(tail -1 gen2.sio.tsv)
[[ $tag == bounds ]]
jq -n --slurpfile inputs "$packet/inputs.json" --argjson prefix "$prefix" --argjson suffix "$suffix" \
    --argjson nonempty "$(awk -F '\t' 'NF==5 && $4>0{n++} END{print n+0}' gen2.sio.tsv)" --arg sha "$(sha reference.elf)" --arg table "$(sha function-intervals.tsv)" \
    --argjson bytes "$(stat -c%s reference.elf)" --argjson rows "$(($(wc -l < gen2.sio.tsv) - 1))" \
    '{status:"SPOROS_DDC_PASS",inputs:$inputs[0],sha256:$sha,bytes:$bytes,
      comparison:(["reference.elf"] + [range(2;8) | "gen" + tostring + ".elf"]),
      function_intervals:{method:"adjacent FN_OFF starts up to ELF entry",rows:$rows,nonempty:$nonempty,
      code_prefix_bytes:$prefix,entry_and_suffix_bytes:$suffix,sha256:$table}}' > receipt.json
echo "SPOROS_DDC_PASS $work/receipt.json"
