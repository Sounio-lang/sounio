#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
awk '$2!="geo" && $2!="schedule.txt"' "$1/geo.sha" >workers.sha
sha256sum -c workers.sha
grep 'hpp$' "$1/frozen.sha" | sha256sum -c -
patch -s geo.cpp -o ni.cpp <"$p/ni.patch"
sed 's/7471104+panel/7471104+65536+panel/' stream.cpp >offset.cpp
sed 's/"stream.cpp"/"offset.cpp"/' "${p%/lag/*}/fresh.cpp" >generator.cpp
g++ -O3 -static -fopenmp -I. generator.cpp -o generate
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" ni.cpp -ldl -o ni
for k in 0 48 96 144;do awk -v k="$k" '{$1+=k;print}' "$1/schedule.txt";done >schedule.txt
sha256sum ni schedule.txt >ni.sha
cat workers.sha >>ni.sha
sha256sum generate ni.sha >freeze.sha
(cd "$p"; sha256sum base.sha ni.patch design.md build.sh panels.sh) >protocol.sha
