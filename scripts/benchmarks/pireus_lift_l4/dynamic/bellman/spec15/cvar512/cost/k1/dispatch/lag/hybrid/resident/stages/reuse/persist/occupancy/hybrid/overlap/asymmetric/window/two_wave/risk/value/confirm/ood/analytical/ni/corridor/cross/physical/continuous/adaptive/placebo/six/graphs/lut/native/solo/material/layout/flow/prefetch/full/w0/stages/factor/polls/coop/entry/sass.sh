#!/bin/bash
# Run inside the entry build with the parent factor build and receipt.
set -euo pipefail
cp "$1"/IndirectStartD{16,250}.cubin .
grep 'IndirectStartD' "$2/../../../../../frozen.sha" |sha256sum -c -
sha256sum -c "$2/entry.sha"
mkdir -p "$2/sass"
"$NVIDIA/bin/nvdisasm" --version >"$2/sass/tools.txt"
"$NVIDIA/bin/ptxas" --version >>"$2/sass/tools.txt"
for kernel in IndirectStartD CoopW EntryB EntryC; do
    for length in 16 250; do
        name=$kernel$length
        "$NVIDIA/bin/nvdisasm" -c "$name.cubin" 2>"$2/sass/$name.stderr" |
            gzip -cn >"$2/sass/$name.sass.gz"
    done
done
cd "$2/sass"
sha256sum *.gz >sass.sha
for kernel in IndirectStartD CoopW EntryB EntryC; do
    echo "$kernel"
    gzip -dc "${kernel}16.sass.gz" | sed -n '/\/\*0000\*\//,/LDG.E.U16/p'
done >entry.txt
