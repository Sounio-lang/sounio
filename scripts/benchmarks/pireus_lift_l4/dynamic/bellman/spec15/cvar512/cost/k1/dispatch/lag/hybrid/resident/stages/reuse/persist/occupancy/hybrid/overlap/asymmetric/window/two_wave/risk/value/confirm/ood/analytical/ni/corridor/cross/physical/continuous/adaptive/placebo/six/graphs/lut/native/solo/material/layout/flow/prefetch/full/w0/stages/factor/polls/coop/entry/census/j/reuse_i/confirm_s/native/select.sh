#!/bin/bash
# CPU-only dispatch test. No CUDA installation or GPU required.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH="$root/stdlib"
ulimit -s unlimited
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cd "$dir"
gcc -Wall -Werror -shared -fPIC -x c -o libcuda.so.1 - <<'C'
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
int cuInit(int flags){return flags;}
int cuDeviceGet(int *d,int idx){*d=7;return idx;}
int cuDevicePrimaryCtxRetain(long *ctx,int d){*ctx=1;return d!=7;}
int cuCtxSetCurrent(long ctx){return ctx!=1;}
int cuDeviceGetAttribute(int *x,int attr,int d){
    int sm=atoi(getenv("SM"));
    if(d!=7 || sm==0 || (attr!=75 && attr!=76))return 1;
    *x=attr==75?sm/10:sm%10;
    return 0;
}
int cuModuleLoad(long *m,const char *path){
    if(!strcmp(path,"Initial16.cubin"))*m=1;
    else if(!strcmp(path,"Initial250.cubin"))*m=2;
    else if(!strcmp(path,"Final16.cubin"))*m=3;
    else if(!strcmp(path,"Final250.cubin"))*m=4;
    else return 1;
    return (atoi(getenv("MISSING")) & (1<<(*m-1)))!=0;
}
int cuModuleGetFunction(long *f,long m,const char *name){*f=m;return strcmp(name,"dyn");}
C
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$here/select.sio" "$dir/select" >compile.log 2>&1 || { tail compile.log;exit 1; }
chmod +x select
check() {
    actual=$(SM="$1" MISSING="$2" LD_LIBRARY_PATH="$dir" ./select)
    echo "sm=$1 missing=$2 got=$actual expected=$3"
    test "$actual" = "$3"
}
check 89 0 341234
check 86 0 121234
check 121 0 121234
check 0 0 121234
check 89 4 141204
check 89 12 121200
check 86 3 000034
check 89 15 000000
