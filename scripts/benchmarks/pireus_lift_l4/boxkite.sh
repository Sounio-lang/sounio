#!/usr/bin/env bash
# Same resident ABI and stimulus for four predictive readouts.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${2:?supply a dedicated directory}
mkdir -p "$dir"
dir=$(cd "$dir" && pwd)
case $1 in
  build)
    cd "$here/../../.."
    export SOUNIO_STDLIB_PATH=$PWD/stdlib
    ulimit -s unlimited
    src=tests/run-pass/sedenion_boxkite_cms_predictive.sio
    "${MADAROS:?use rebuilt Madaros}" --check "$src"
    "$MADAROS" --native-v2-compile "$src" "$dir/check"
    chmod +x "$dir/check"
    "$dir/check"
    src=benchmarks/gpu/pireus_d_persistent_l4.sio
    "$MADAROS" --check "$src"
    "$MADAROS" --native-v2-compile "$src" "$dir/events"
    chmod +x "$dir/events"
    for mode in scalar boxkite adaptive direct2d; do
      flag=--$mode
      def=${mode^^}
      if [[ $mode == scalar ]]; then flag=--scalar-only; def=SCALAR_ONLY; fi
      "$MADAROS" --emit-pireus-d-persistent "$flag" >"$dir/$mode-pure-normal.ptx"
      "$MADAROS" --emit-pireus-d-persistent "$flag" --stress >"$dir/$mode-pure-stress.ptx"
      gcc -O3 -fopenmp -DTHREE_TIER -D"$def" "$here/persistent_oracle.c" -lm -o "$dir/oracle"
      "$dir/oracle" >"$dir/$def.bin" 2>"$dir/$def.csv"
    done
    cd "$dir"
    sha256sum -c "$here/boxkite.sha256"
    ;;
  scores)
    cd "$dir"
    gcc -Wall -Wextra -O2 "$here/boxkite_scores.c" -lm -o scores
    ./scores >scores.csv
    ;;
  run|reverse)
    cd "$dir"
    sha256sum -c "$here/boxkite.sha256"
    order=(scalar boxkite adaptive direct2d)
    if [[ $1 == reverse ]]; then order=(direct2d adaptive boxkite scalar); fi
    for mode in "${order[@]}"; do
      flag=--$mode
      def=${mode^^}
      if [[ $mode == scalar ]]; then flag=--scalar-only; def=SCALAR_ONLY; fi
      ./events "$flag" <"$def.bin" | tee "$mode.log"
      awk -v tiers=1 -v single="$mode" -v csv="$mode.times" -f "$here/persistent.awk" "$mode.log"
    done
    ;;
  controls)
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    cd "$scratch"
    for word in 6 8 10; do
      module=boxkite-pure-normal.ptx
      cp "$dir/$module" .
      case $word in
        6) sed -i '/st.global.s64 \[%in+48\]/i\    @%reject add.s64 %a0, %a0, 1;' "$module" ;;
        8) sed -i '/@%reject mov.b64 %a2, %saved2;/d' "$module" ;;
        10) sed -i '/st.global.s64 \[%in+80\]/i\    @%reject add.s64 %b0, %b0, 1;' "$module" ;;
      esac
      rc=0
      "$dir/events" --boxkite <"$dir/BOXKITE.bin" >check.log || rc=$?
      test "$rc" = 9
      grep -Fx "CPU_DIFF window lane word 96 0 $word" check.log
    done
    echo CONTROLS_PASS
    ;;
  *) echo "usage: $0 build|run|reverse|scores|controls DIR" >&2; exit 2 ;;
esac
