#!/bin/bash
# Run in the job working directory after building ./q4.
set -euo pipefail
work=$PWD
if command -v g++ >/dev/null; then
    cxx=(g++)
else
    archive=zig-x86_64-linux-0.14.1.tar.xz
    if [[ -f ${G0S_CXX_ARCHIVE:-/nonexistent} ]]; then
        cp "$G0S_CXX_ARCHIVE" "$archive"
    else
        curl --retry 3 -fsSLo "$archive" "https://ziglang.org/download/0.14.1/$archive"
    fi
    echo "24aeeec8af16c381934a6cd7d95c807a8cb2cf7df9fa40d359aa884195c4716c  $archive" | sha256sum -c -
    tar -xJf "$archive"
    export ZIG_GLOBAL_CACHE_DIR="$work/zig-cache"
    cxx=("$work/zig-x86_64-linux-0.14.1/zig" c++ -target x86_64-linux-musl)
fi
"${cxx[@]}" -std=c++23 -O2 experiments/tribe_music_a3/q4_refusals.cpp -o q4_refusals
for mode in empty nr nonfinite; do
    ./q4_refusals "$work/refusal" "$mode"
    touch refusal-counts.log
    if ./q4 "$work/refusal" "$work/refusal-counts.log" > refusal.tsv 2> refusal.err; then
        echo "expected refusal for $mode"
        exit 1
    fi
    cat refusal.err
    test ! -s refusal.tsv
    case "$mode" in
        empty) grep -Fxq 'empty parcel P001' refusal.err ;;
        nr) grep -Eq 'zero NR residual variance .*hemi-L.*func.gii' refusal.err ;;
        nonfinite) grep -Eq 'refused .*hemi-L.*func.gii status=9' refusal.err ;;
    esac
done
