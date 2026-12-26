#!/usr/bin/env bash
# Build the certificate module from fresh compiler observations in a clean directory.
set -euo pipefail
caller=$PWD
mode=${1:-all}
input=
action=
artifact=
case $mode in
  all|kernel|native|trace|producer) [[ $# -le 1 ]] || exit 2 ;;
  live|verify)
    if [[ $mode == verify && $# != 3 ]] || (( $# < 2 || $# > 3 )); then
      echo 'Usage: bash replay.sh live source.sio [out.lean] | verify source.sio saved.lean' >&2
      exit 2
    fi
    # Madaros uses both source spelling and cwd to search for imports.
    input=$2
    if [[ $# == 3 ]]; then
      artifact=$3
      if [[ $artifact != /* ]]; then artifact=$caller/$artifact; fi
    fi
    action=$mode
    mode=live ;;
  *) echo 'Usage: bash replay.sh [all|kernel|native|trace|producer|live source.sio]' >&2; exit 2 ;;
esac
if [[ -n ${SOUC_BIN:-} ]]; then SOUC_BIN=$(realpath -- "$SOUC_BIN"); fi
if [[ -n ${SOUNIO_STDLIB_PATH:-} && $SOUNIO_STDLIB_PATH != /* ]]; then
  SOUNIO_STDLIB_PATH=$caller/$SOUNIO_STDLIB_PATH
fi
cd "$(dirname "$0")"
root=$(cd ../../.. && pwd)
export PYTHONDONTWRITEBYTECODE=1 ELAN_TOOLCHAIN=leanprover/lean4:v4.33.0
t=$(mktemp -d)
t=$(realpath "$t")
trap 'rm -r -- "$t"' EXIT
ulimit -c 0
ulimit -s 524288
if [[ -z ${SOUC_BIN:-} ]]; then
  if [[ $mode == native || $mode == trace ]]; then
    bash "$root/scripts/lib/materialize_madaros_prebuilt.sh"
    SOUC_BIN=$root/bin/madaros-linux-x86_64
  else
    bash "$root/scripts/ci/build_modular_madaros.sh" "$t/madaros"
    SOUC_BIN=$t/madaros
  fi
fi
source "$root/scripts/lib/resolve_souc.sh"
sounio_require_souc
SOUC_BIN=$(realpath "$SOUC_BIN")
export SOUC_BIN SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$root/stdlib}"
sha256sum "$SOUC_BIN"

if [[ $mode != live ]]; then
  sha256sum -c --quiet inputs.sha256
  python3 plan.py "$t"
  (cd "$t" && sha256sum -c "$OLDPWD/generated.sha256")
fi
if [[ $mode == producer ]]; then
  python3 ../multioption/producer.py
  exit 0
fi
if [[ $mode == kernel || $mode == all || $mode == live ]]; then
  export LEAN_PATH="$t"
  cp ../nativeoption/Path.lean ../multioption/{Multi,Live}.lean ../objects/*.lean "$t/"
  if [[ $mode == live ]]; then
    (cd "$caller" && python3 "$root/formal/e426/multioption/live.py" "$t" "$input")
  else
    python3 ../multioption/live.py "$t"
  fi
  # Compare bytes before checking a saved certificate. Never elaborate
  # a user-supplied Lean file. Only the regenerated data module is loaded.
  if [[ $mode == live && $action == verify ]]; then
    cmp -- "$t/LiveUnits.lean" "$artifact"
  fi
  (
    cd "$t"
    lean --version
    for m in Path Multi Objects Realize Layout Simulation Certificate Live LiveUnits; do
      lean -j1 -DwarningAsError=true -o "$m.olean" "$m.lean" >"$m.log" || { cat "$m.log"; exit 1; }
    done
    cat Live.log
    if [[ $mode == live ]]; then
      cat LiveUnits.log
      grep -E '^(-- source|theorem ok_|theorem verdict_)' LiveUnits.lean
    else
      for m in Witness Reach; do
        lean -j1 -DwarningAsError=true -o "$m.olean" "$m.lean" >"$m.log" || { cat "$m.log"; exit 1; }
      done
      lean -j1 -DwarningAsError=true Trials.lean >proofs.txt || { tail -40 proofs.txt; exit 1; }
    fi
  )
  if [[ $mode == live && $action == live && -n $artifact ]]; then
    (set -C; cat "$t/LiveUnits.lean" >"$artifact")
  fi
  echo 'OP2_LIVE_KERNEL_OK'
  if [[ $mode == live ]]; then exit 0; fi
  python3 audit.py "$t" kernel
fi
if [[ $mode == native || $mode == all ]]; then
  python3 run.py "$t" >"$t/native.tsv"
  python3 extra.py "$t" >"$t/extra.tsv"
  python3 audit.py "$t" native
fi
if [[ $mode == trace || $mode == all ]]; then
  python3 direct.py "$t" >"$t/direct.tsv"
  python3 audit.py "$t" trace
fi
