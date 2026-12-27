#!/bin/bash
# Compare the complete executable sections, including scheduling bits.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
code() {
    local offset size
    read -r offset size < <(readelf -SW "$1" 2>/dev/null | awk '/ \.text\.dyn / {print $(NF-6),$(NF-5)}')
    test "$((16#$size))" -gt 0
    dd if="$1" bs=1 skip="$((16#$offset))" count="$((16#$size))" status=none
}
for tool in "$@";do
    "$tool" --version|grep release
    for f in {Initial,CoopW,Final}{16,250};do
        "$tool" -arch=sm_89 -O3 "$f.ptx" -o "$tmp/$f.cubin"
        code "$tmp/$f.cubin" >"$tmp/new"
        code "$f.cubin" >"$tmp/base"
        cmp "$tmp/new" "$tmp/base"
        echo "$f $(wc -c <"$tmp/new") $(sha256sum "$tmp/new"|cut -d' ' -f1)"
    done
done
