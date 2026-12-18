#!/bin/bash
# From the diagnostic build. Reuse one physical window per stream.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sed -e 's/Y \*latent)const{/Y *latent,S \&history)const{/' \
    -e 's/for(int w=0;w<368;w++){/for(int w=0;w<=288;w++){/' \
    -e 's/Y \*tab=buf+(n+2)\*256\*w+i;/Y *tab=buf+i;/' \
    -e '/last=st.fit();/a\            if(w<288){Audit audit;run(history,tab,n,4292,nullptr,audit);}' \
    -e 's/p.generate(i,buf.data(),latent.data());/{ S unused{}; p.generate(i,buf.data(),latent.data(),unused); }/' spec.cpp >stream.cpp
g++ -O3 -static -fopenmp -I. "$p/cohort.cpp" -o cohort
python3 - "$1" >cases <<'PY'
import numpy as np,sys
for row in np.loadtxt(sys.argv[1],delimiter=',',dtype=np.int64):
    f,s,_,_,b=row[-70:].reshape(5,14)
    if f[1]==288 and b[7]==1:
        print(*row[:4],f[3],s[3],f[5]-s[5])
PY
tar czf - cases cohort | slurm-live srun -p cpu-hpc -n1 -c16 --mem=2G -t 00:08:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID >&2
OMP_NUM_THREADS=16 ./cohort <cases' >cohort.csv
test "$(wc -l <cohort.csv)" = 2056
