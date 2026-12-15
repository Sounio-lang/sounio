#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${2:?supply a fresh directory}
mkdir -p "$dir"
dir=$(cd "$dir" && pwd)
gates=(current robust)
extra=()
scenes=(clean spike step plateau)
if [[ ${3:-} == --dual ]]; then
  gates=(provisional dual)
  scenes=(ababc ababc16 ababc64)
  extra=(--dual)
fi
if [[ ${3:-} == --provisional ]]; then
  gates=(robust provisional)
  extra=(--provisional)
fi
case $1 in
  canary)
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    gcc -O3 -fopenmp -DSESSION_PRIOR=37 "$here/gate_oracle.c" -lm -o "$scratch/oracle"
    cd "$scratch"
    ./oracle --provisional
    mv provisional-plateau.bin "$dir/canary.bin"
    ;;
  check-prior)
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    cd "$scratch"
    # Translate the initial session and every target by 37 on scratch PTX.
    for panel in normal stress; do
      sed 's/mov.s64 %a0, 0;/mov.s64 %a0, 37;\n    st.global.s64 [%out+56], %a0;/;s/add.s64 %err, %err, 5;/add.s64 %err, %err, 42;/' \
        "$dir/provisional-plateau-$panel.ptx" >"grid-pure-$panel.ptx"
    done
    echo "MODEL canary provisional-plateau"
    "$dir/events" --provisional-gate <"$dir/canary.bin"
    echo PRIOR_PASS
    ;;
  build)
    cd "$here/../../.."
    export SOUNIO_STDLIB_PATH=$PWD/stdlib
    ulimit -s unlimited
    src=benchmarks/gpu/pireus_d_persistent_l4.sio
    "${MADAROS:?set to rebuilt Madaros}" --check "$src"
    "$MADAROS" --native-v2-compile "$src" "$dir/events"
    chmod +x "$dir/events"
    for gate in "${gates[@]}"; do
      for scene in "${scenes[@]}"; do
        opts=(--emit-pireus-d-persistent --generalize --direct2d --adaptive --dispersion "--gate-$scene")
        if [[ $gate != current ]]; then opts+=(--robust-gate); fi
        if [[ $gate == provisional ]]; then opts+=(--provisional); fi
        if [[ $gate == dual ]]; then opts+=(--provisional --dual-gate); fi
        "$MADAROS" "${opts[@]}" >"$dir/$gate-$scene-normal.ptx"
        "$MADAROS" "${opts[@]}" --stress >"$dir/$gate-$scene-stress.ptx"
      done
    done
    ;;
  oracle|scores)
    src=gate_$1.c
    if [[ $1 == scores && ${3:-} == --dual ]]; then src=dual_scores.c; fi
    gcc -O3 -fopenmp "$here/$src" -lm -o "$dir/$1"
    cd "$dir"
    "./$1" "${extra[@]}"
    ;;
  run|reverse|controls)
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    cd "$scratch"
    if [[ $1 == controls ]]; then
      if [[ ${3:-} == --dual ]]; then
        # Force one-bit faults on rejected state and on the first swap.
        for word in 6 7 15 16; do
          window=95
          case $word in
            6|7) window=113; reg=a$((word-6)); marker='mov.s64 %a1, %mix;'; pred= ;;
            15) reg=count; marker='audit_tiers:'; pred=@%reject ;;
            16) reg=evidence; marker='audit_tiers:'; pred=@%reject ;;
          esac
          sed "/$marker/a\\    $pred xor.b64 %$reg, %$reg, 1;" "$dir/dual-ababc-normal.ptx" >grid-pure-normal.ptx
          rc=0
          "$dir/events" --gate-sweep <"$dir/dual-ababc.bin" >check.log || rc=$?
          test "$rc" = 9
          grep -Fx "CPU_DIFF window lane word $window 0 $word" check.log
        done
        echo CONTROLS_PASS
        exit 0
      fi
      for word in 6 8 10 18; do
        p=grid-pure-normal.ptx
        cp "$dir/${gates[1]}-spike-normal.ptx" "$p"
        case $word in
          6) sed -i '/st.global.s64 \[%in+48\]/i\    @%reject add.s64 %a0, %a0, 1;' "$p" ;;
          8) sed -i '/@%reject mov.b64 %a2, %saved2;/d' "$p" ;;
          10) sed -i '/st.global.s64 \[%in+80\]/i\    @%reject add.s64 %b0, %b0, 1;' "$p" ;;
          18) sed -i '/@%reject mov.b64 %ema, %prior_ema;/d' "$p" ;;
        esac
        rc=0
        "$dir/events" --gate-sweep <"$dir/${gates[1]}-spike.bin" >check.log || rc=$?
        test "$rc" = 9
        grep -Fx "CPU_DIFF window lane word 64 0 $word" check.log
      done
      if [[ ${3:-} == --provisional ]]; then
        # Corrupt either side of the first provisional transfer.
        for word in 6 7; do
          cp "$dir/provisional-step-normal.ptx" "$p"
          sed -i "/write_overlay:/a\\    add.s64 %a0, %a0, 1;" "$p"
          if [[ $word == 7 ]]; then
            sed -i '/add.s64 %a0, %a0, 1;/d; /sub.s64 %a1, %session, %a0;/a\    add.s64 %a1, %a1, 1;' "$p"
          fi
          rc=0
          "$dir/events" --provisional-gate <"$dir/provisional-step.bin" >check.log || rc=$?
          test "$rc" = 9
          grep -Fx "CPU_DIFF window lane word 68 0 $word" check.log
        done
      fi
      echo CONTROLS_PASS
      exit 0
    fi
    if [[ $1 == reverse ]]; then
      gates=("${gates[1]}" "${gates[0]}")
      if [[ ${3:-} == --dual ]]; then scenes=(ababc64 ababc16 ababc)
      else scenes=(plateau step spike clean); fi
    fi
    for scene in "${scenes[@]}"; do
      for gate in "${gates[@]}"; do
        m=$gate-$scene
        echo "MODEL $1 $m"
        cp "$dir/$m-normal.ptx" grid-pure-normal.ptx
        cp "$dir/$m-stress.ptx" grid-pure-stress.ptx
        host=--gate-sweep
        if [[ $gate == provisional ]]; then host=--provisional-gate; fi
        "$dir/events" "$host" <"$dir/$m.bin"
      done
    done
    ;;
  *) exit 2 ;;
esac
