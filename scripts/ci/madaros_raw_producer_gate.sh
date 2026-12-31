#!/usr/bin/env bash
# Exercise a raw self-compile. Stamped builds have independent compatibility
# rules, so an executable with a manifest must not be substituted here.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
raw=${MADAROS_RAW_BIN:?supply the raw Gen2 ELF}
ulimit -s 1048576
ulimit -c 0
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/cache"
cp "$raw" "$work/copy"
cp "$raw" "$work/changed"
# An ELF overlay leaves the program intact but changes its content identity.
printf 'sounio-cache-control' >>"$work/changed"
export SOUNIO_MODULE_IR_CACHE_DIR="$work/cache" SOUNIO_MODULE_IR_CACHE_TRACE=1
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
fixture=tests/multimodule/madaros_imported_call_arity_13_main.sio
build() {
    local compiler=$1 label=$2 expected=$3
    "$compiler" compile "$fixture" -o "$work/$label.elf" >"$work/$label.log" 2>&1 ||
        { cat "$work/$label.log" >&2; exit 1; }
    if [[ $expected == hit ]]; then
        grep -Fq 'module_ir_cache: hit mode=frontend' "$work/$label.log"
        grep -Fq 'module_ir_cache: hit mode=seed' "$work/$label.log"
    else
        grep -Fq 'module_ir_cache: write mode=frontend' "$work/$label.log"
        if grep -Fq 'module_ir_cache: hit mode=' "$work/$label.log"; then
            cat "$work/$label.log" >&2
            exit 1
        fi
    fi
    cmp "$work/cold.elf" "$work/$label.elf"
}
build "$raw" cold miss
build "$work/copy" identical hit
build "$work/changed" different miss
build "$work/changed" again hit
build "$raw" original hit
echo MADAROS_RAW_PRODUCER_OK
