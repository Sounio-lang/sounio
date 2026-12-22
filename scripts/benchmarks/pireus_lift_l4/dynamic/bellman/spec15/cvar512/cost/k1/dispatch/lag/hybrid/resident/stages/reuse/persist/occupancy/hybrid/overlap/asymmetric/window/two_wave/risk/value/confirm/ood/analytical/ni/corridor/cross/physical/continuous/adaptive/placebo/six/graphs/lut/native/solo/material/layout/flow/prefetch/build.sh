#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
cp "$1"/{run,Indirect*.cubin,inputs.sha} .
cp "$2"/{panel.cubin,ids,groups,bank} .
cp "$1/Flow6.ptx" RP.ptx
cp "$1/Flow6.cubin" RP.cubin
sha256sum -c inputs.sha
bash "$x/assemble.sh" 2>assembly.txt
sha256sum *.ptx >ptx.sha
sha256sum run Indirect*.cubin Flow?.cubin >flow.sha
