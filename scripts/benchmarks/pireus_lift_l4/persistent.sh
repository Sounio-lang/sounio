#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${2:?supply a dedicated persistent benchmark directory}
case ${1:-} in
  build)
    mkdir -p "$dir"
    dir=$(cd "$dir" && pwd)
    cd "$here/../../.."
    export SOUNIO_STDLIB_PATH=$PWD/stdlib
    ulimit -s unlimited
    src=benchmarks/gpu/pireus_d_persistent_l4.sio
    "${MADAROS:?set MADAROS to the rebuilt compiler}" --check "$src"
    "$MADAROS" --native-v2-compile "$src" "$dir/events"
    chmod +x "$dir/events"
    for mode in pure native; do
      for panel in normal stress; do
        opts=()
        if [[ $mode == native ]]; then opts+=(--guarded-q18); fi
        if [[ $panel == stress ]]; then opts+=(--stress); fi
        "$MADAROS" --emit-pireus-d-persistent "${opts[@]}" > "$dir/$mode-$panel.ptx"
      done
    done
    gcc -O3 -fopenmp "$here/persistent_oracle.c" -lm -o "$dir/oracle"
    "$dir/oracle" > "$dir/reference.bin" 2> "$dir/reference.log"
    cat "$dir/reference.log"
    cd "$dir"
    sha256sum -c "$here/persistent.sha256"
    ;;
  run)
    cd "$dir"
    sha256sum -c "$here/persistent.sha256"
    ./events <reference.bin | tee run.log
    awk -v csv=timings.csv -f "$here/persistent.awk" run.log
    ;;
  *) echo "usage: $0 build|run DIR" >&2; exit 2 ;;
esac
