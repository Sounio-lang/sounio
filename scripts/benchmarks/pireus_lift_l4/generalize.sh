#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${2:?supply dedicated directory}
mkdir -p "$dir"
dir=$(cd "$dir" && pwd)

build_model() {
  local model=$1
  shift
  "$MADAROS" --emit-pireus-d-persistent --generalize "${extra[@]}" "$@" >"$dir/$model-normal.ptx"
  "$MADAROS" --emit-pireus-d-persistent --generalize "${extra[@]}" --stress "$@" >"$dir/$model-stress.ptx"
}

extra=()
defs=()
host=--generalize
fault=3
if [[ ${3:-} == --six-phase ]]; then
  extra=(--six-phase)
  defs=(-DSIX_PHASE)
  host=--six-phase
  fault=131
fi
case $1 in
  build)
    cd "$here/../../.."
    export SOUNIO_STDLIB_PATH=$PWD/stdlib
    ulimit -s unlimited
    src=benchmarks/gpu/pireus_d_persistent_l4.sio
    "${MADAROS:?set to rebuilt Madaros}" --check "$src"
    "$MADAROS" --native-v2-compile "$src" "$dir/events"
    chmod +x "$dir/events"
    build_model A --scalar-only
    build_model B --boxkite
    build_model C --adaptive
    build_model D --direct2d
    build_model E --direct2d --adaptive
    build_model F --adaptive --dispersion
    if [[ $host == --six-phase ]]; then build_model G --direct2d --adaptive --dispersion; fi
    ;;
  oracle)
    models=(A:SCALAR_ONLY B:BOXKITE C:ADAPTIVE D:DIRECT2D E:DIRECT2D,ADAPTIVE F:ADAPTIVE,DISPERSION)
    if [[ $host == --six-phase ]]; then models+=(G:DIRECT2D,ADAPTIVE,DISPERSION); fi
    for pair in "${models[@]}"; do
      IFS=, read -ra flags <<<"${pair#*:}"
      gcc -O3 -fopenmp -DTHREE_TIER -DGENERALIZE "${defs[@]}" "${flags[@]/#/-D}" "$here/persistent_oracle.c" -lm -o "$dir/oracle"
      "$dir/oracle" >"$dir/${pair%:*}.bin"
    done
    ;;
  run|reverse)
    cd "$dir"
    order=(A B C D E F)
    if [[ $host == --six-phase ]]; then order+=(G); fi
    if [[ $1 == reverse ]]; then
      if [[ $host == --six-phase ]]; then order=(G F E D C B A); else order=(F E D C B A); fi
    fi
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    cd "$scratch"
    for m in "${order[@]}"; do
      echo "MODEL $1 $m"
      cp "$dir/$m-normal.ptx" grid-pure-normal.ptx
      cp "$dir/$m-stress.ptx" grid-pure-stress.ptx
      "$dir/events" "$host" <"$dir/$m.bin" | tee "$dir/$1-$m.log"
    done
    ;;
  trace)
    flags=(-O3 -fopenmp -DTHREE_TIER -DGENERALIZE -DSIX_PHASE -DADAPTIVE)
    gcc "${flags[@]}" -DDISPERSION -DTRACE_SCALE "$here/persistent_oracle.c" -lm -o "$dir/trace"
    echo panel,steps,window,updates,mean_threshold >"$dir/trace.csv"
    "$dir/trace" 2>>"$dir/trace.csv" | cmp - "$dir/F.bin"
    gcc "${flags[@]}" -DKNOWN_SCALE "$here/persistent_oracle.c" -lm -o "$dir/known"
    "$dir/known" >"$dir/known.bin"
    ;;
  scores)
    gcc "${defs[@]}" -Wall -Wextra -O2 "$here/generalize_scores.c" -lm -o "$dir/scores"
    cd "$dir"
    ./scores >scores.csv
    ;;
  controls)
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    cd "$scratch"
    for word in 6 8 10 18; do
      p=grid-pure-normal.ptx
      cp "$dir/F-normal.ptx" "$p"
      case $word in
        6) sed -i '/st.global.s64 \[%in+48\]/i\    @%reject add.s64 %a0, %a0, 1;' "$p" ;;
        8) sed -i '/@%reject mov.b64 %a2, %saved2;/d' "$p" ;;
        10) sed -i '/st.global.s64 \[%in+80\]/i\    @%reject add.s64 %b0, %b0, 1;' "$p" ;;
        18) sed -i '/@%reject mov.b64 %ema, %prior_ema;/d' "$p" ;;
      esac
      rc=0
      "$dir/events" "$host" <"$dir/F.bin" >check.log || rc=$?
      test "$rc" = 9
      grep -Fx "CPU_DIFF window lane word $fault 0 $word" check.log
    done
    echo CONTROLS_PASS
    ;;
  *) exit 2 ;;
esac
