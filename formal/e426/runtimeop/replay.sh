#!/usr/bin/env bash
# Regenerate both sides of the frozen comparison in a fresh directory.
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../.. && pwd)
export PYTHONDONTWRITEBYTECODE=1 ELAN_TOOLCHAIN=leanprover/lean4:v4.33.0
case ${1:-all} in
  all|kernel|native|trace|producer) mode=${1:-all} ;;
  *) echo 'Usage: bash replay.sh [all|kernel|native|trace|producer]' >&2; exit 2 ;;
esac
t=$(mktemp -d)
trap 'rm -r -- "$t"' EXIT
sha256sum -c --quiet inputs.sha256
python3 plan.py "$t"
(cd "$t" && sha256sum -c "$OLDPWD/generated.sha256")
if [[ "$mode" == kernel || "$mode" == all ]]; then
  export LEAN_PATH="$t"
  cp ../nativeoption/Path.lean ../multioption/{Multi,Instances}.lean ../objects/*.lean "$t/"
  (
    cd "$t"
    lean --version
    for m in Path Multi Instances Objects Realize Layout Simulation Certificate Witness Reach; do
      lean -j1 -DwarningAsError=true -o "$m.olean" "$m.lean" >"$m.log" || { cat "$m.log"; exit 1; }
    done
    lean -j1 -DwarningAsError=true Trials.lean >proofs.txt || { tail -40 proofs.txt; exit 1; }
  )
  python3 audit.py "$t" kernel
fi
if [[ "$mode" != kernel ]]; then
  ulimit -c 0
  ulimit -s 524288
  if [[ "$mode" == producer ]]; then
    : "${SOUC_BIN:?set SOUC_BIN to a current-source Madaros}"
  fi
  if [[ -z ${SOUC_BIN:-} ]]; then
    bash "$root/scripts/lib/materialize_madaros_prebuilt.sh"
    SOUC_BIN=$root/bin/madaros-linux-x86_64
  fi
  source "$root/scripts/lib/resolve_souc.sh"
  sounio_require_souc
  SOUC_BIN=$(realpath "$SOUC_BIN")
  export SOUC_BIN SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$root/stdlib}"
  sha256sum "$SOUC_BIN"
  if [[ "$mode" == producer ]]; then
    python3 ../multioption/producer.py
    exit 0
  fi
  if [[ "$mode" != trace ]]; then
    python3 run.py "$t" >"$t/native.tsv"
    python3 extra.py "$t" >"$t/extra.tsv"
    python3 audit.py "$t" native
  fi
  if [[ "$mode" != native ]]; then
    python3 direct.py "$t" >"$t/direct.tsv"
    python3 audit.py "$t" trace
  fi
fi
