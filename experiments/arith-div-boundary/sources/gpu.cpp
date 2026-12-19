// Link to the CUDA driver ABI. Only the driver is needed on the Slurm worker.
#include "io.hpp"
#include <array>
#include <iterator>
struct CUctx_st; struct CUmod_st; struct CUfunc_st; struct CUstream_st;
using Ptr=unsigned long long;
extern "C" {
int cuInit(unsigned);
int cuDeviceGet(int*,int);
int cuDeviceGetName(char*,int,int);
int cuDevicePrimaryCtxRetain(CUctx_st**,int);
int cuCtxSetCurrent(CUctx_st*);
int cuModuleLoadData(CUmod_st**,const void*);
int cuModuleGetFunction(CUfunc_st**,CUmod_st*,const char*);
int cuMemAlloc_v2(Ptr*,std::size_t);
int cuMemcpyHtoD_v2(Ptr,const void*,std::size_t);
int cuMemcpyDtoH_v2(void*,Ptr,std::size_t);
int cuLaunchKernel(CUfunc_st*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,
                   unsigned,CUstream_st*,void**,void**);
int cuCtxSynchronize();
}
#define CHECK(call) do { int rc=(call); if (rc) throw std::runtime_error( #call " CUDA error "+std::to_string(rc)); } while(false)
int main() {
    auto rows=vectors();
    std::vector<std::array<Word,5>> data;
    for (const Row& r: rows) data.push_back({Word(r.op=="sqrt"),r.x,r.y,0,0});
    static_assert(sizeof(data[0])==20);
    auto in=readFile("sources/boundary.ptx");
    std::string ptx{std::istreambuf_iterator<char>(in),{}};
    int dev;
    char name[256]{};
    CUctx_st* ctx;
    CUmod_st* mod;
    CUfunc_st* kernel;
    CHECK(cuInit(0));
    CHECK(cuDeviceGet(&dev,0));
    CHECK(cuDeviceGetName(name,sizeof(name),dev));
    std::cout << "CUDA device: " << name << '\n';
    CHECK(cuDevicePrimaryCtxRetain(&ctx,dev));
    CHECK(cuCtxSetCurrent(ctx));
    CHECK(cuModuleLoadData(&mod,ptx.c_str()));
    CHECK(cuModuleGetFunction(&kernel,mod,"boundary"));
    Ptr buf;
    auto bytes=data.size()*sizeof(data[0]);
    CHECK(cuMemAlloc_v2(&buf,bytes));
    CHECK(cuMemcpyHtoD_v2(buf,data.data(),bytes));
    unsigned n=data.size();
    void* args[]={&buf,&n};
    CHECK(cuLaunchKernel(kernel,(n+127)/128,1,1,128,1,1,0,nullptr,args,nullptr));
    CHECK(cuCtxSynchronize());
    CHECK(cuMemcpyDtoH_v2(data.data(),buf,bytes));
    std::ofstream on("gpu-on.txt"),off("gpu-off.txt");
    for (unsigned i=0;i<n;++i) {
        on << key(rows[i]) << ' ' << hexword(data[i][3]) << '\n';
        off << key(rows[i]) << ' ' << hexword(data[i][4]) << '\n';
    }
    on.close(); off.close();
    return !(on && off);
}
