#!/bin/bash
set -euo pipefail
arch=$1
case "$arch" in
  86) target=sm_86 ;;
  89|121) target=sm_89 ;;
  *) exit 2 ;;
esac
for kernel in {Fast,Initial,Final,IndirectRetryD,IndirectFinishD}{16,250} panel IndirectNativePublish;do
    opts=()
    if [[ $kernel == Fast* ]];then opts=(--maxrregcount=128);fi
    sed "s/\.target sm_89/.target $target/" "$2/$kernel.ptx" >"$kernel.ptx"
    ptxas -arch=sm_"$arch" -O3 -v "${opts[@]}" "$kernel.ptx" -o "$kernel.cubin"
    if [[ $arch == 89 && $kernel != Final* ]];then cmp "$kernel.cubin" "$3/$kernel.cubin";fi
done
sha256sum *.ptx >ptx.sha
sha256sum *.cubin >confirm.sha
