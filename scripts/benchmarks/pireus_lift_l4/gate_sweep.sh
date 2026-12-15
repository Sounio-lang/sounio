#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${2:?supply a fresh directory}
mkdir -p "$dir"
dir=$(cd "$dir" && pwd)
case $1 in
  build)
    cd "$here/../../.."
    export SOUNIO_STDLIB_PATH=$PWD/stdlib
    ulimit -s unlimited
    src=benchmarks/gpu/pireus_d_persistent_l4.sio
    "${MADAROS:?set to rebuilt Madaros}" --check "$src"
    "$MADAROS" --native-v2-compile "$src" "$dir/events"
    chmod +x "$dir/events"
    for gate in current robust; do
      for scene in clean spike step plateau; do
        opts=(--emit-pireus-d-persistent --generalize --direct2d --adaptive --dispersion "--gate-$scene")
        if [[ $gate == robust ]]; then opts+=(--robust-gate); fi
        "$MADAROS" "${opts[@]}" >"$dir/$gate-$scene-normal.ptx"
        "$MADAROS" "${opts[@]}" --stress >"$dir/$gate-$scene-stress.ptx"
      done
    done
    ;;
  oracle|scores)
    gcc -O3 -fopenmp "$here/gate_$1.c" -lm -o "$dir/$1"
    cd "$dir"
    "./$1"
    ;;
  run|reverse|controls)
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    cd "$scratch"
    if [[ $1 == controls ]]; then
      for word in 6 8 10 18; do
        p=grid-pure-normal.ptx
        cp "$dir/robust-spike-normal.ptx" "$p"
        case $word in
          6) sed -i '/st.global.s64 \[%in+48\]/i\    @%reject add.s64 %a0, %a0, 1;' "$p" ;;
          8) sed -i '/@%reject mov.b64 %a2, %saved2;/d' "$p" ;;
          10) sed -i '/st.global.s64 \[%in+80\]/i\    @%reject add.s64 %b0, %b0, 1;' "$p" ;;
          18) sed -i '/@%reject mov.b64 %ema, %prior_ema;/d' "$p" ;;
        esac
        rc=0
        "$dir/events" --gate-sweep <"$dir/robust-spike.bin" >check.log || rc=$?
        test "$rc" = 9
        grep -Fx "CPU_DIFF window lane word 64 0 $word" check.log
      done
      echo CONTROLS_PASS
      exit 0
    fi
    gates=(current robust)
    scenes=(clean spike step plateau)
    if [[ $1 == reverse ]]; then gates=(robust current); scenes=(plateau step spike clean); fi
    for scene in "${scenes[@]}"; do
      for gate in "${gates[@]}"; do
        m=$gate-$scene
        echo "MODEL $1 $m"
        cp "$dir/$m-normal.ptx" grid-pure-normal.ptx
        cp "$dir/$m-stress.ptx" grid-pure-stress.ptx
        "$dir/events" --gate-sweep <"$dir/$m.bin"
      done
    done
    ;;
  *) exit 2 ;;
esac
