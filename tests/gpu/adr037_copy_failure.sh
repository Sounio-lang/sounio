#!/usr/bin/env bash
# Inject failure after the first output has been published. CPU replay is unsafe.
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/two.sio" <<'SIO'
kernel reversible fn pair(n: i64, a: &![i64], b: &![i64]) with GPU, Panic {
    let i = gpu.thread_id.x
    if i < n {
        a[i] += 1
        b[i] += 2
    } ensure (i < n)
}
fn main() -> i32 with GPU, Panic, Mut {
    var a: [i64; 2] = [0; 2]
    var b: [i64; 2] = [0; 2]
    pair(2, &!a, &!b)
    0
}
SIO
./bin/souc build "$tmp/two.sio" --gpu-launch-report -o "$tmp/two" >"$tmp/plan" 2>&1 || { cat "$tmp/plan"; exit 1; }
grep -F 'launch: pair device [extent,slice_out,slice_out]' "$tmp/plan"
chmod +x "$tmp/two"
cat > "$tmp/mock.cpp" <<'CPP'
using ptr = unsigned long;
using size_t = __SIZE_TYPE__;
extern "C" long write(int, const void*, size_t);
extern "C" {
int cuInit(unsigned) { return 0; }
int cuDeviceGet(int *d,int) { *d=0; return 0; }
int cuCtxCreate_v2(void **c,unsigned,int) { *c=(void*)1; return 0; }
int cuModuleLoadData(void **m,const void*) { *m=(void*)2; return 0; }
int cuModuleGetFunction(void **f,void*,const char*) { *f=(void*)3; return 0; }
int cuMemAlloc_v2(ptr *p,size_t) { static ptr n=0; *p=++n; return 0; }
int cuMemFree_v2(ptr) { return 0; }
int cuMemcpyHtoD_v2(ptr,const void*,size_t) { return 0; }
int cuLaunchKernel(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**) { return 0; }
int cuCtxSynchronize() { return 0; }
int cuMemcpyDtoH_v2(void *out,ptr,size_t bytes) {
    static int count=0;
    if (bytes!=16) return 1;
    if (++count==1) { static_cast<ptr*>(out)[0]=1; return 0; }
    const char msg[] = "second DtoH refused\n";
    write(2,msg,sizeof(msg)-1);
    return 1;
}
}
CPP
expect_failure() {
    local rc=0
    "$@" 2>"$tmp/run" || rc=$?
    grep -Fx 'second DtoH refused' "$tmp/run"
    echo "second-copy exit=$rc"
    test "$rc" = 74
}
g++ -shared -fPIC -O2 "$tmp/mock.cpp" -o "$tmp/libcuda.so.1"
expect_failure env LD_LIBRARY_PATH="$tmp" "$tmp/two"

# Optional cross-check with the target dynamic loader and libc from libc6-arm64-cross.
if [[ -n "${ADR037_ARM_SYSROOT:-}" ]]; then
    mkdir "$tmp/arm"
    clang++ --target=aarch64-linux-gnu -nostdlib -fuse-ld=lld -shared -fPIC \
        "$tmp/mock.cpp" -o "$tmp/arm/libcuda.so.1"
    ./bin/souc compile "$tmp/two.sio" --target aarch64-unknown-linux-gnu -o "$tmp/arm/two"
    chmod +x "$tmp/arm/two"
    expect_failure qemu-aarch64 -L "$ADR037_ARM_SYSROOT" -E LD_LIBRARY_PATH="$tmp/arm" "$tmp/arm/two"
fi
