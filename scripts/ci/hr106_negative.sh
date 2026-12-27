#!/usr/bin/env bash
set -eo pipefail
if (( $# != 1 )) && ! [[ $# == 2 && $2 == --host-only ]]; then
    echo "usage: $0 PROFILE [--host-only]" >&2
    exit 2
fi
q=$(realpath "${1:?expected audited default profile directory}")
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for i in clean auto query reset;do
case $i in
 clean) cp "$q/hr9.cpp" "$tmp/top.cpp";;
 auto) sed 's/static int64_t state/int64_t state/' "$q/hr9.cpp" > "$tmp/top.cpp";;
 query) sed 's/v_out\[v_i\] = v_s\[v_i\];/v_out[v_i] = v_s[v_i]; v_s[v_i] = 0;/' "$q/hr9.cpp" > "$tmp/top.cpp";;
 reset) sed 's/v_s\[v_i\] = 0LL;/v_s[v_i] = v_s[v_i];/' "$q/hr9.cpp" > "$tmp/top.cpp";;
esac
g++ -std=c++14 -O2 -fsanitize=undefined -fno-sanitize-recover=all "$tmp/top.cpp" "$q/hr9_tb.cpp" -o "$tmp/test"
rc=0; "$tmp/test" || rc=$?
echo "$i rc=$rc"
[[ "$i:$rc" =~ ^(clean:0|auto:1|query:1|reset:1)$ ]]
done
if [[ ${2:-} == --host-only ]]; then
    echo HR106_HOST_NEGATIVE_PASS
    exit 0
fi
cp "$q"/{hr9.cpp,hr9_tb.cpp,hr106.tcl,run.sh} "$tmp"
cp -r "$q/rtl" "$tmp/"
python3 -B scripts/ci/hr106_hls.py "$tmp" >/dev/null
for file in "$tmp/rtl/sim/tv/"{cdatafile/c,rtldatafile/rtl}.hr9.autotvout_gmem1.dat;do
 printf '\001' |dd of="$file" bs=1 seek=423 conv=notrunc status=none
done
if python3 -B scripts/ci/hr106_hls.py "$tmp" > "$tmp/reject" 2>&1;then exit 1;fi
grep 'ValueError: snapshot 3' "$tmp/reject"
echo HR106_NEGATIVE_PASS
