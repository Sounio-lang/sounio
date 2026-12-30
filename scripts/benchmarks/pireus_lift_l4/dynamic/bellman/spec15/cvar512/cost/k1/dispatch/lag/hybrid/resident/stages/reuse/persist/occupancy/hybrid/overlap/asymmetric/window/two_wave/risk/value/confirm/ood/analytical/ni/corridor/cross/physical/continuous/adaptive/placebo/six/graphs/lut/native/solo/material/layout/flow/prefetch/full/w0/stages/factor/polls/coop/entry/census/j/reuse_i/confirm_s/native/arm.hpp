// LP64 Driver API adapter for the frozen mirror on AArch64.
// The bootstrap compiler's indirect call emitter stops after x7. CUDA launch
// needs eleven arguments. Keep the graph and the measured loop in mirror.sio.
#include <cuda.h>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <ctime>
#include <unistd.h>
#include <dlfcn.h>
using i64 = long;
using i32 = int;
using u8 = unsigned char;
using string = const char*;
static_assert(sizeof(i64)==8);
struct CudaExec { void *cuda; bool ok; };
struct Queue { CUstream s; CUevent start,stop; bool ok; };
inline i64 read_i64(i64 p,i64 i){return ((i64*)p)[i];}
inline void write_i64(i64 p,i64 i,i64 v){((i64*)p)[i]=v;}
inline i64 heap_alloc(i64 n){return (i64)calloc(n,1);}
inline i64 ce_arg(i64 x){auto p=new i64(x);return (i64)p;}
inline string pb_cstr(string x){return x;}
inline void print(string x){fputs(x,stdout);}
inline void print_int(i64 x){printf("%ld",x);}
inline void println(string x){puts(x);}
inline double f32_bits_to_f64(i64 x){float f;memcpy(&f,&x,4);return f;}
inline CudaExec ce_open(){
    CUdevice dev; CUcontext ctx;
    auto lib=dlopen("libcuda.so.1",RTLD_NOW);
    return {lib,lib && !cuInit(0) && !cuDeviceGet(&dev,0) &&
        !cuDevicePrimaryCtxRetain(&ctx,dev) && !cuCtxSetCurrent(ctx)};
}
inline i64 ce_alloc(CudaExec*,i64 n){CUdeviceptr p;return cuMemAlloc(&p,n)?0:p;}
inline i64 ce_function(CudaExec*,i64 m,string name){CUfunction f;return cuModuleGetFunction(&f,(CUmodule)m,name)?0:(i64)f;}
inline Queue ce_queue(CudaExec*){Queue q{};q.ok=!cuStreamCreate(&q.s,1);return q;}
inline Queue ce_prepare_timed(CudaExec*){Queue t{};t.ok=!cuEventCreate(&t.start,0)&&!cuEventCreate(&t.stop,0);return t;}
inline i64 ce_queue_stream(Queue*q){return (i64)q->s;}
inline bool ce_queue_wait(Queue*q){return !cuStreamSynchronize(q->s);}
inline bool ce_queue_start(Queue*t,Queue*q){return !cuEventRecord(t->start,q->s);}
inline double ce_queue_stop_ms(Queue*t,Queue*q){
    float ms;
    if(cuEventRecord(t->stop,q->s)||cuEventSynchronize(t->stop)||cuEventElapsedTime(&ms,t->start,t->stop))return 0;
    return ms;
}
inline bool ce_queue_fill(Queue*q,i64 p,int v,i64 n){return !cuMemsetD8Async(p,v,n,q->s);}
inline int ce_h2d(CudaExec*,i64 p,i64 h,i64 n){return cuMemcpyHtoD(p,(void*)h,n);}
inline int ce_d2h(CudaExec*,i64 h,i64 p,i64 n){return cuMemcpyDtoH((void*)h,p,n);}
inline bool ce_enqueue(Queue*,Queue*q,i64 f,int x,int y,i64 args){
    return !cuLaunchKernel((CUfunction)f,x,1,1,y,1,1,0,q->s,(void**)args,nullptr);
}
