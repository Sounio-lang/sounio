#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
mode=${1:---differential}
case $mode in --differential|--no-lean-single|--return-only|--code-capacity-only) ;; *) exit 2 ;; esac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
seed=$root/bin/souc-lean-single-x86_64
vm=$here/sporos_vm
corpus=$here/l2-corpus
sha() { local digest; digest=$(sha256sum -- "$1") && printf '%s\n' "${digest%% *}"; }
if [[ $mode == --differential ]]; then
    [[ $(sha "$seed") == "$(jq -er .output_seed.sha256 "$seed.SeedReceipt.json")" ]]
fi
source "$here/l2_bootstrap.sh"
build_l2 "$work" > "$work/build.log" 2> "$work/build.stderr"
test ! -s "$work/build.stderr"
(cd "$corpus" && sha256sum --quiet -c SHA256SUMS)
tar xzf "$corpus/inputs.tar.gz" -C "$work"
# Re-extract the live signature registry. A compiler edit must exercise the
# edited declarations and helpers, even when the expected native result is 42.
{
    sed -nE '/^var (FNSIG_[[:alnum:]_]+|SCAN_TY(_HASH|_NEXT)?):/p' "$root/self-hosted/compiler/lean_single.sio"
    for fn in scan_fnsig_param_type fnsig_intern_scratch; do
        sed -n "/^fn $fn(/,/^}/p" "$root/self-hosted/compiler/lean_single.sio"
    done
    cat "$corpus/signature-main.sio.inc"
} > "$work/blobs/live-registry"
awk -F '\t' 'BEGIN{OFS=FS} $2=="check_wide_signature_registry" && $3=="compile"{$4="live-registry"} {print}' "$corpus/cases.tsv" > "$work/cases"
source "$root/scripts/lib/resolve_souc.sh"
sounio_require_souc
SOUNIO_SOUC_ENGINE=madaros "$SOUC_BIN" compile "$here/l2_diff.sio" -o "$work/verdict"
"${CXX:-c++}" -std=c++23 -O2 "$here/l2_diff.cpp" -o "$work/twin"
"${CXX:-c++}" -std=c++23 -O2 "$here/l2_wait.cpp" -o "$work/wait"
cd "$work"
# A shell exit 143 and death by SIGTERM represent distinct observations.
"$work/wait" /bin/sh -c 'exit 143' 3> control.status
[[ $(<control.status) == 143 ]]
wait_rc=0
"$work/wait" /bin/sh -c 'kill -TERM $$' 3> control.status || wait_rc=$?
[[ $wait_rc == 2 && ! -s control.status ]]
mkdir cpp sio
cpp_rc=0
(cd cpp && "$work/twin" "$mode" "$work/cases" "$work/blobs" "$vm" "$work/l2.spb" "$seed") || cpp_rc=$?
cd sio
: > observed.tsv
: > streams.tsv
while IFS=$'\t' read -r id group kind input status stdout stderr product args before after envflag; do
    if [[ $mode == --code-capacity-only ]]; then [[ $group == check_code_capacity ]] || continue
    else [[ $group != check_code_capacity ]] || continue; fi
    if [[ $mode == --return-only && $group != check_returns ]]; then continue; fi
    if [[ $mode != --differential && $kind == seed* ]]; then continue; fi
    rm -rf cwd
    mkdir cwd
    if [[ $before != - ]]; then
        IFS=, read -ra files <<< "$before"
        for pair in "${files[@]}"; do
            name=${pair%%=*}
            value=${pair#*=}
            if [[ $value == sparse ]]; then truncate -s 4294967303 "cwd/$name"
            else cp "$work/blobs/$value" "cwd/$name"; fi
        done
    fi
    data=/dev/null
    case $kind in
        compile) data=$work/blobs/$input; cmd=("$vm" "$work/l2.spb" 268435456) ;;
        seed) rm -f seed.elf; cmd=("$seed" "../../blobs/$input" "../seed.elf") ;;
        native|seedrun)
            exe=$input
            [[ $kind == native ]] || exe=seed.elf
            chmod u+x "$exe"
            cmd=("$PWD/$exe")
            if [[ $args != - ]]; then
                IFS=, read -ra values <<< "$args"
                for v in "${values[@]}"; do
                    # read -d '' preserves trailing newlines in argv bytes.
                    arg=''
                    IFS= read -rd '' arg < "$work/blobs/$v" || :
                    cmd+=("$arg")
                done
            fi ;;
        *) exit 2 ;;
    esac
    launch=("$work/wait")
    if [[ $envflag == env ]]; then launch=(env -i SPOROS_ARGV_SENTINEL='not an argument' "$work/wait"); fi
    (cd cwd && "${launch[@]}" "${cmd[@]}") < "$data" > stdout 2> stderr 3>status
    rc=$(<status)
    out=$(sha stdout)
    err=$(sha stderr)
    generated=-
    if [[ $kind == seed && -f seed.elf ]]; then generated=$(sha seed.elf); fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$id" "$rc" "$out" "$err" "$generated" >> streams.tsv
    if [[ $kind == compile && $rc == 0 && ! -e $out ]]; then cp stdout "$out"; fi
    elf=-
    if [[ $kind == seed ]]; then
        out='*'; err='*'
        if [[ -f seed.elf ]]; then
            elf=invalid
            if [[ $(od -An -N4 -tx1 seed.elf | tr -d ' ') == 7f454c46 ]]; then elf=elf; fi
        fi
    fi
    state=''
    for path in cwd/*; do
        [[ -e $path ]] || continue
        value=sparse
        if [[ ${path##*/} != sparse || $(stat -c%s "$path") != 4294967303 ]]; then value=$(sha "$path"); fi
        state+=${state:+,}${path##*/}=$value
    done
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$rc" "$out" "$err" "$elf" "${state:--}" >> observed.tsv
done < "$work/cases"
sio_rc=0
"$work/verdict" "$work/cases" "$mode" observed.tsv || sio_rc=$?
if [[ -n ${L2_EVIDENCE_DIR:-} ]]; then
    mkdir "$L2_EVIDENCE_DIR"
    cp observed.tsv "$L2_EVIDENCE_DIR/sio.tsv"; cp streams.tsv "$L2_EVIDENCE_DIR/sio-streams.tsv"
    cp ../cpp/observed.tsv "$L2_EVIDENCE_DIR/cpp.tsv"; cp ../cpp/streams.tsv "$L2_EVIDENCE_DIR/cpp-streams.tsv"
fi
cmp observed.tsv ../cpp/observed.tsv
cmp streams.tsv ../cpp/streams.tsv
[[ $cpp_rc == 0 && $sio_rc == 0 ]] || { echo "C++ status $cpp_rc, Sounio status $sio_rc" >&2; exit 1; }
case $mode in
    --return-only) verdict=L2_RETURN_PASS ;;
    --code-capacity-only) verdict=L2_CODE_CAPACITY_PASS ;;
    --differential) verdict=L2_DIFF_PASS ;;
    *) verdict=L2_NATIVE_PASS ;;
esac
echo "$verdict observations=$(wc -l < observed.tsv) agreement_sha256=$(sha observed.tsv)"
