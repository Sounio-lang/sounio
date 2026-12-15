#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${2:?supply a dedicated persistent benchmark directory}
extra=()
defines=()
prefix=
manifest=persistent.sha256
tiers=0
if [[ ${3:-} == --three-tier ]]; then
  extra=(--three-tier)
  defines=(-DTHREE_TIER)
  prefix=tiers-
  manifest=three_tier.sha256
  tiers=1
elif [[ $# != 2 ]]; then
  echo "usage: $0 build|run DIR [--three-tier]" >&2
  exit 2
fi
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
        opts=("${extra[@]}")
        if [[ $mode == native ]]; then opts+=(--guarded-q18); fi
        if [[ $panel == stress ]]; then opts+=(--stress); fi
        "$MADAROS" --emit-pireus-d-persistent "${opts[@]}" > "$dir/$prefix$mode-$panel.ptx"
      done
    done
    gcc -O3 -fopenmp "${defines[@]}" "$here/persistent_oracle.c" -lm -o "$dir/oracle"
    "$dir/oracle" > "$dir/reference.bin" 2> "$dir/reference.log"
    if ((tiers)); then
      echo 'steps,window,level,rejected,session_after,fast_after,core_rmse,session_rmse,online_rmse' > "$dir/adaptation.csv"
      cat "$dir/reference.log" >> "$dir/adaptation.csv"
    else
      cat "$dir/reference.log"
    fi
    cd "$dir"
    sha256sum -c "$here/$manifest"
    ;;
  run)
    cd "$dir"
    sha256sum -c "$here/$manifest"
    ./events "${extra[@]}" <reference.bin | tee run.log
    awk -v tiers="$tiers" -v csv=timings.csv -f "$here/persistent.awk" run.log
    ;;
  *) echo "usage: $0 build|run DIR" >&2; exit 2 ;;
esac
