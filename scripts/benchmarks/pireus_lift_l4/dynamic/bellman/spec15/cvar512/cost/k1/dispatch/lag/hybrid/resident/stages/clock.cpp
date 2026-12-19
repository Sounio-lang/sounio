#include "clock-header.hpp"

int main(){
    setbuf(stdout,nullptr);
    ifstream in("policy");
    Point p;
    while(in>>p.n>>p.density>>p.warps>>p.gain)policy.push_back(p);
    assert(policy.size()==418);
    validate_inputs();
    Arm &a=arms[1];
    vector<int> cold;
    for(int r:mixed)if(arms[0].gold[r].row[31]!=1)cold.push_back(r);
    mt19937 rng(734118);
    void *lib=dlopen("libcuda.so.1",RTLD_NOW);
    assert(lib);
    LOAD(cuInit);LOAD(cuDevicePrimaryCtxRetain);LOAD(cuCtxSetCurrent);
    LOAD(cuModuleLoad);LOAD(cuModuleGetFunction);LOAD(cuMemAlloc);
    LOAD(cuMemcpyHtoD);LOAD(cuMemcpyDtoH);LOAD(cuMemsetD32Async);
    LOAD(cuLaunchKernel);LOAD(cuStreamCreate);LOAD(cuStreamSynchronize);
    CUcontext ctx;
    CHECK(cuInit(0));CHECK(cuDevicePrimaryCtxRetain(&ctx,0));CHECK(cuCtxSetCurrent(ctx));
    CUstream stream;
    CHECK(cuStreamCreate(&stream,CU_STREAM_DEFAULT));
    CUfunction fn[3];
    int k=0;
    for(string name:{"Sentinel","Fused","Route"}){
        CUmodule mod;
        CHECK(cuModuleLoad(&mod,("Clock"+name+".cubin").c_str()));
        CHECK(cuModuleGetFunction(&fn[k++],mod,name=="Route"?"small":"dyn"));
    }
    int n=65536,steps=16,cfg=5124;
    bool control=false;
    vector<S> host(n);
    vector<Y> tab(n*252);
    CUdeviceptr snap,out,counts,record,clocks;
    I ts[258];
    CHECK(cuMemAlloc(&snap,n*sizeof(S)));
    CHECK(cuMemAlloc(&out,n*80*8));
    CHECK(cuMemAlloc(&a.data,n*252*2));
    CHECK(cuMemAlloc(&counts,16));CHECK(cuMemAlloc(&record,32));
    CHECK(cuMemAlloc(&clocks,sizeof ts));
    void *args[]={&snap,&out,&a.data,&steps,&n,&cfg,&counts,&record,&clocks};
    void *probe[]={&snap,&out,&a.data,&steps,&n,&cfg,&counts,&clocks};
    void *lookup[]={&record,&counts,&clocks};
    for(int dwell:{2,4,8,16,32,64})for(bool gradual:{false,true})
    for(int phase=0;phase<int(size(cycle));phase++)
    for(int age=gradual && phase?-3:0;age<dwell;age++){
#include "clock-batch.inc"
        printf("clock %d %d %d %d %d %d %u",gradual,dwell,phase,age,eligible,warps,fields[0]);
        for(int rep=-1;rep<5;rep++)for(int j=0;j<2;j++){
            int fused=(j+rep+1)%2;
            CHECK(cuMemsetD32Async(counts,0,4,stream));
            CHECK(cuMemsetD32Async(record,0,8,stream));
            CHECK(cuMemsetD32Async(clocks,0,516,stream));
            if(fused)CHECK(cuLaunchKernel(fn[1],1,1,1,128,1,1,0,stream,args,nullptr));
            else{
                CHECK(cuLaunchKernel(fn[0],4,1,1,32,1,1,0,stream,probe,nullptr));
                CHECK(cuLaunchKernel(fn[2],1,1,1,1,1,1,0,stream,lookup,nullptr));
            }
            CHECK(cuStreamSynchronize(stream));
            unsigned rec[8],actual[4];
            CHECK(cuMemcpyDtoH(ts,clocks,sizeof ts));
            CHECK(cuMemcpyDtoH(rec,record,sizeof rec));
            CHECK(cuMemcpyDtoH(actual,counts,sizeof actual));
            for(int i=0;i<4;i++)assert(actual[i]==expected[i]);
            for(int i:{0,5,6,7})assert(fields[i]==rec[i]);
            I start=ts[0],last=0;
            for(int i=0;i<256;i+=2){
                assert(ts[i]>0 && ts[i+1]>=ts[i]);
                start=min(start,ts[i]);last=max(last,ts[i+1]);
            }
            assert(ts[257]>=ts[256] && ts[256]>=last);
            if(rep>=0)printf(" %d %lld %lld %lld",fused,last-start,ts[256]-last,ts[257]-ts[256]);
        }
        puts("");
    }
    puts("PASS");
}
