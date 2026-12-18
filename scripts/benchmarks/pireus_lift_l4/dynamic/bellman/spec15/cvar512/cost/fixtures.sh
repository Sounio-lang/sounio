#!/bin/bash
# From the diagnostic build. Reuse one physical window per stream.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sed -e 's/Y \*latent)const{/Y *latent,S \&history)const{/' \
    -e 's/for(int w=0;w<368;w++){/for(int w=0;w<=288;w++){/' \
    -e 's/Y \*tab=buf+(n+2)\*256\*w+i;/Y *tab=buf+i;/' \
    -e '/last=st.fit();/a\            if(w<288){Audit audit;run(history,tab,n,4292,nullptr,audit);}' \
    -e 's/p.generate(i,buf.data(),latent.data());/{ S unused{}; p.generate(i,buf.data(),latent.data(),unused); }/' spec.cpp >stream.cpp
g++ -O3 -static -fopenmp -I. "$p/fixtures.cpp" -o fixtures
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$p/.." python3 - "$1" <<'PY'
import os,sys,numpy as np
from report import load,verify
cwd=os.getcwd()
os.chdir(sys.argv[1])
x,d=load()
verify(x,d)
os.chdir(cwd)
mask=x[:,5]==288
np.savetxt('cases',x[mask,:4],fmt='%d')
d[mask][:,[0,1,7,10]].tofile('expected')
PY
tar czf - cases fixtures | slurm-live srun -p cpu-hpc -n1 -c32 --mem=2G -t 00:12:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID >&2
OMP_NUM_THREADS=32 ./fixtures <cases' >inputs
test "$(stat -c%s inputs)" = "$((21835*640))"
