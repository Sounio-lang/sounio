#!/usr/bin/env bash
# From the repo root, MADAROS=/absolute/path/to/rebuilt/madaros native_d.sh build DIR
# Transfer DIR to the L4 if needed, then native_d.sh run DIR.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${2:?supply the benchmark directory}
case ${1:-} in
  build)
    mkdir -p "$dir"
    dir=$(cd "$dir" && pwd)
    cd "$here/../../.."
    export SOUNIO_STDLIB_PATH=$PWD/stdlib
    ulimit -s unlimited
    src=benchmarks/gpu/pireus_d_native_l4.sio
    "${MADAROS:?set MADAROS to the rebuilt compiler}" --check "$src"
    "$MADAROS" --native-v2-compile "$src" "$dir/events"
    chmod +x "$dir/events"
    for mode in pure native; do
      for panel in normal stress; do
        opts=()
        if [[ $mode == native ]]; then opts+=(--guarded-q18); fi
        if [[ $panel == stress ]]; then opts+=(--stress); fi
        "$MADAROS" --emit-pireus-d-kernel "${opts[@]}" > "$dir/$mode-$panel.ptx"
      done
    done
    gcc -O3 -fopenmp -DPIREUS_STANDALONE "$here/mixed_oracle.c" -o "$dir/oracle"
    "$dir/oracle" > "$dir/oracle.bin"
    cd "$dir"
    sha256sum -c "$here/native_d.sha256"
    ;;
  compare)
    cd "$dir"
    sha256sum -c "$here/native_d.sha256"
    ./events --compare-launch < oracle.bin | tee launch.log
    awk -v csv=launch.csv -f "$here/native_d_launch.awk" launch.log
    ;;
  run)
    cd "$dir"
    sha256sum -c "$here/native_d.sha256"
    ./events < oracle.bin | tee events.log
    awk -f "$here/native_d.awk" events.log
    ;;
  *) echo "usage: $0 build|run|compare DIR" >&2; exit 2 ;;
esac
