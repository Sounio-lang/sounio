#!/bin/bash
# Rebuild the companion PTX with the same frozen generators as confirm_s.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH="$root/stdlib"
ulimit -s unlimited
build=$(realpath "$1")
c="$root/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost"
p="$c/../../.."
d="$c/k1/dispatch"
v="$d/lag/hybrid/resident"
o="$v/stages/reuse/persist/occupancy"
a=$(realpath "$here/../..")
b=${a%/full/w0/*}
q=${a%/continuous/*}
r=${a%/risk/*}/risk
cp "$p/risk64/models.json" "$p/../oracle.cpp" "$build"/{inputs,expected,spec.cpp,policy} .
for op in wait veto warp; do
    f=pireus_dynamic
    fn="gpu_emit_$op()"
    file=$op
    if [[ $op == warp ]];then
        f=pireus_gp2_ptx
        fn='gpu_emit_gp2_warp(false)'
        file=NativePublish
    fi
    cp "$root/self-hosted/gpu/$f.sio" emit.sio
    echo "fn main() with IO { $fn }" >>emit.sio
    "$root/bin/madaros-linux-x86_64" --native-v2-compile emit.sio emit >emit.log 2>&1
    chmod +x emit
    ./emit >"$file.ptx"
done
cp veto.ptx fixed.ptx
python3 "$p/emit.py"
python3 "$p/spec15/emit.py"
tail -3 "$p/spec15/manifest" |sha256sum -c -
head -12 "$p/spec15/factor512/adapt.py" |python3 - "$p/spec15"
head -90 "$c/../kernel.py" |python3
python3 "$c/layout.py"
python3 "$c/k1/emit.py"
python3 "$d/probe.py"
sed -n '/^sed .* >Sentinel.ptx$/p' "$d/lag/hybrid/run.sh" |bash -e
for script in "$v/emit.py" "$v/stages/fuse.py" "$v/stages/reuse/emit.py" "$o/emit.py" "$o/hybrid/guard.py" "$o/hybrid/overlap/emit.py";do
    python3 "$script"
done
sed -n '/^for n in (16,250):/,$p' "$r/emit.py" |python3 -c 'from pathlib import Path;import sys;exec(sys.stdin.read())'
sha256sum -c "$q/continuous/ptx.sha"
python3 "$q/continuous/emit.py"
python3 "$b/../../../specialize.py"
cp IndirectFlow16.ptx base.ptx
python3 "$b/../variants.py"
cp Flow6.ptx Flow0.ptx
sha256sum -c "$a/../../../../../../inputs.sha"
python3 "$a/../../../../../../lower.py"
cp "$b/../../../../panel.ptx" .
bash "$here/emit.sh" "$build"
