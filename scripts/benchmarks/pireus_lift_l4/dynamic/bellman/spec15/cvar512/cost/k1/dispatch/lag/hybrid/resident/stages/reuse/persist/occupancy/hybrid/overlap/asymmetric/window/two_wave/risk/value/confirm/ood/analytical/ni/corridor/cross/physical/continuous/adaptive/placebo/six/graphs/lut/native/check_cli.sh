#!/bin/bash
set -euo pipefail
ulimit -s unlimited
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
bin/souc-lean-single-x86_64 self-hosted/compiler/main.sio madaros >seed.log 2>&1 || { tail seed.log; exit 1; }
if grep '^error' seed.log;then exit 1;fi
chmod +x madaros
./madaros --emit-gp2-warp >Publish.ptx
./madaros --emit-gp2-warp --profile-probe >ProbeTime.ptx
sha256sum bin/souc-lean-single-x86_64 madaros Publish.ptx ProbeTime.ptx
cmp Publish.ptx WarpPublish.ptx
cmp ProbeTime.ptx WarpProbeTime.ptx
echo PASS
