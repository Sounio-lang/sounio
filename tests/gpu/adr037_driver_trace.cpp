// Test-only libcuda.so.1. Resolve the system driver by absolute path.
// Log completed copies, so a successful CPU fallback cannot qualify as CUDA.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <cstring>
using ptr = std::uint64_t;
static void *symbol(const char *name) {
    static void *driver = dlopen(std::getenv("ADR037_DRIVER"), RTLD_NOW | RTLD_LOCAL);
    void *p = driver ? dlsym(driver, name) : nullptr;
    if (!p) { std::fprintf(stderr, "Missing CUDA symbol %s: %s\n", name, dlerror()); std::exit(2); }
    return p;
}
#define CALL(name, ...) reinterpret_cast<decltype(&name)>(symbol(#name))(__VA_ARGS__)
extern "C" {
int cuInit(unsigned a) { return CALL(cuInit,a); }
int cuDeviceGet(int *a,int b) { return CALL(cuDeviceGet,a,b); }
int cuCtxCreate_v2(void **a,unsigned b,int c) { return CALL(cuCtxCreate_v2,a,b,c); }
int cuModuleLoadData(void **a,const void *b) { return CALL(cuModuleLoadData,a,b); }
int cuMemAlloc_v2(ptr *a,size_t b) { return CALL(cuMemAlloc_v2,a,b); }
int cuMemFree_v2(ptr a) { return CALL(cuMemFree_v2,a); }
int cuMemcpyHtoD_v2(ptr a,const void *b,size_t c) { return CALL(cuMemcpyHtoD_v2,a,b,c); }
static void *entry;
static char kernel[128];
static bool launched, synced;
int cuModuleGetFunction(void **a,void *b,const char *c) {
    int rc = CALL(cuModuleGetFunction,a,b,c);
    if (!rc) { entry = *a; std::snprintf(kernel,sizeof kernel,"%s",c); }
    return rc;
}
int cuLaunchKernel(void *f,unsigned x,unsigned y,unsigned z,unsigned bx,unsigned by,unsigned bz,
                   unsigned sm,void *stream,void **args,void **extra) {
    int rc = CALL(cuLaunchKernel,f,x,y,z,bx,by,bz,sm,stream,args,extra);
    launched = !rc && f == entry;
    synced = false;
    return rc;
}
int cuCtxSynchronize() {
    int rc = CALL(cuCtxSynchronize);
    synced = launched && !rc;
    return rc;
}
int cuMemcpyDtoH_v2(void *dst,ptr src,size_t bytes) {
    int rc = CALL(cuMemcpyDtoH_v2,dst,src,bytes);
    if (!rc && synced) std::fprintf(stderr,"CUDA_DONE %s %zu\n",kernel,bytes);
    launched = synced = false;
    return rc;
}
}
