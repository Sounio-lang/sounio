// Link to the CUDA driver ABI. Only the driver is needed on the Slurm worker.
#include "io.hpp"
#include <array>
#include <algorithm>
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
int main(int argc, char** argv) {
    if (argc!=3) throw std::runtime_error("usage: standalone corpus output");
    auto corpus=readFile(argv[1]);
    const std::array<std::string,4> ops={"add","sub","mul","fma"};
    std::vector<std::array<Word,5>> data;
    for (std::string line; std::getline(corpus,line);) {
        auto f=fields(line);
        if (f.size()!=5) throw std::runtime_error("invalid corpus");
        auto op=std::find(ops.begin(),ops.end(),f[0]);
        if (op==ops.end()) throw std::runtime_error("unknown operation");
        data.push_back({Word(op-ops.begin()),word(f[1]),word(f[2]),word(f[3]),0xdeadbeef});
    }
    if (!corpus.eof() || data.size()!=106992) throw std::runtime_error("incomplete corpus");
    static_assert(sizeof(data[0])==20);
    auto in=readFile("sources/standalone.ptx");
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
    CHECK(cuModuleGetFunction(&kernel,mod,"standalone"));
    Ptr buf;
    auto bytes=data.size()*sizeof(data[0]);
    CHECK(cuMemAlloc_v2(&buf,bytes));
    CHECK(cuMemcpyHtoD_v2(buf,data.data(),bytes));
    unsigned n=data.size();
    void* args[]={&buf,&n};
    CHECK(cuLaunchKernel(kernel,(n+127)/128,1,1,128,1,1,0,nullptr,args,nullptr));
    CHECK(cuCtxSynchronize());
    CHECK(cuMemcpyDtoH_v2(data.data(),buf,bytes));
    std::ofstream out(argv[2]);
    for (const auto& row : data) {
        out << ops[row[0]];
        for (int j=1;j<5;++j) out << ' ' << hexword(row[j]);
        out << '\n';
    }
    out.close();
    return !out;
}
