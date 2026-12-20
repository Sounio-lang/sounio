#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c tested.sha
sha256sum -c frozen.sha
mkdir -p ablation
cp $(awk '{print $2}' tested.sha) ablation/
cd ablation
# Score as usual, mask the action in a fourth mode in the shared predictor.
sed '/^done:$/a setp.eq.u32 %p,%mode,3; @%p mov.u32 %width,0;' ../Predict.ptx >Predict.ptx
"$NVIDIA/bin/ptxas" -arch=sm_89 --maxrregcount=128 -O3 -v Predict.ptx -o Predict.cubin 2>assembly.txt
sed -e 's/num=7,reps=9/num=8,reps=8/' -e 's/1,-1,2,-1};/1,-1,2,-1,3};/' \
    -e 's/unsigned h\[3\]/unsigned h[4]/' -e 's/{0,3,5,6}/{0,3,5,6,7}/g' \
    -e '/mt19937 rng/a\    mt19937 orderSeed(188034);' \
    -e '/unsigned prediction=last;/a\        int order[num]={0,1,2,3,4,5,6,7}; shuffle(order,order+num,orderSeed);' \
    -e 's/int u=(it+j+phase+age+4)%num;/int u=order[(it+j)%num];/' \
    -e '/,m,want\[1\]);/a\                        if(m==3)want[1]=0;' \
    ../risk.cpp >risk.cpp
grep -q "if(m==3)" risk.cpp
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I.. -I"$NVIDIA/include" risk.cpp -ldl -o risk
sha256sum $(awk '{print $2}' ../tested.sha) >tested.sha
(cd "$p"; sha256sum ablate.sh) >protocol.sha
sed -n '/^tar czf/,$p' "$p/run.sh" | bash -eo pipefail
