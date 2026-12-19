#include "reference.hpp"

const char *kernels[]={"Rank","Max","Select","GatherRank","GatherMax"};
const char *labels[]={"Rank","Max","PackedRank","PackedMax"};

double lifetime(const I *ts,int n,int slots){
    I first=ts[0],last=0,total=0;
    for(int w=0;w<n;w+=32){
        I lo=ts[2*w],hi=ts[2*w+1];
        for(int i=w;i<min(n,w+32);i++){
            lo=min(lo,ts[2*i]);hi=max(hi,ts[2*i+1]);
        }
        assert(hi>lo);
        first=min(first,lo);last=max(last,hi);total+=hi-lo;
    }
    return 100.*total/(last-first)/slots;
}

int main(){
    setbuf(stdout,nullptr);
    prepare();
    Arm &a=arms[1];
    assert(a.k==1);
    void *lib=dlopen("libcuda.so.1",RTLD_NOW);
    assert(lib);
    LOAD(cuInit);LOAD(cuDevicePrimaryCtxRetain);LOAD(cuCtxSetCurrent);
    LOAD(cuDeviceGetAttribute);LOAD(cuModuleLoad);LOAD(cuModuleGetFunction);
    LOAD(cuFuncGetAttribute);LOAD(cuOccupancyMaxActiveBlocksPerMultiprocessor);
    LOAD(cuMemAlloc);LOAD(cuMemcpyHtoD);LOAD(cuMemcpyDtoH);LOAD(cuMemcpyDtoDAsync);
    LOAD(cuMemsetD32Async);LOAD(cuLaunchKernel);LOAD(cuEventCreate);LOAD(cuEventRecord);
    LOAD(cuEventSynchronize);LOAD(cuEventElapsedTime);
    CUcontext ctx;
    CHECK(cuInit(0));CHECK(cuDevicePrimaryCtxRetain(&ctx,0));CHECK(cuCtxSetCurrent(ctx));
    int sm,threads;
    CHECK(cuDeviceGetAttribute(&sm,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,0));
    CHECK(cuDeviceGetAttribute(&threads,CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,0));
    CUfunction fn[2][5];
    for(int clock=0;clock<2;clock++)for(int k=0;k<5;k++){
        string file=string(kernels[k])+(clock?"Clock":"")+".cubin";
        CUmodule m;
        CHECK(cuModuleLoad(&m,file.c_str()));
        auto &f=fn[clock][k];
        CHECK(cuModuleGetFunction(&f,m,"dyn"));
        int regs,local,blocks;
        CHECK(cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,f));
        CHECK(cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,f));
        CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,f,32,0));
        printf("resource %s regs=%d local=%d warps=%d/%d sm=%d\n",file.c_str(),regs,local,blocks,threads/32,sm);
    }
    CUdeviceptr snap,state,out,queue,timers;
    CHECK(cuMemAlloc(&snap,capacity*sizeof(S)));CHECK(cuMemAlloc(&state,capacity*sizeof(S)));
    CHECK(cuMemAlloc(&out,capacity*312*8));CHECK(cuMemAlloc(&a.data,capacity*252*2));
    CHECK(cuMemAlloc(&queue,(capacity+1)*4));CHECK(cuMemAlloc(&timers,capacity*32));
    CUevent ready,end;
    CHECK(cuEventCreate(&ready,0));CHECK(cuEventCreate(&end,0));
    for(int n:{1,256,capacity})for(bool active:{false,true}){
        auto &ids=active?dense:mixed;
        int eligible=0;
        vector<S> host(n);
        vector<Y> tab(max(n,256)*252);
        vector<I> result(n*312),ts(n*4);
        vector<unsigned> slots(n+1);
        for(int i=0;i<n;i++){
            int r=ids[i%ids.size()];
            host[i]=source[r].state;
            eligible+=arms[0].gold[r].row[31]==1;
            for(int t=0;t<252;t++)
                tab[(i/256*252+t)*256+i%256]=t<2?a.meta[r][t]:source[r].samples[t];
        }
        CHECK(cuMemcpyHtoD(snap,host.data(),n*sizeof(S)));
        CHECK(cuMemcpyHtoD(a.data,tab.data(),tab.size()*2));
        for(int steps:{16,250}){
            vector<double> times[4];
            int cfg=5124;
            auto replay=[&](int u,int clock,bool timed,bool verify){
                bool packed=u>=2;
                CUdeviceptr second=timers+n*16;
                void *direct[]={&state,&out,&a.data,&steps,&n,&cfg,&timers};
                void *select[]={&state,&out,&a.data,&steps,&n,&cfg,&queue,&timers};
                void *gather[]={&state,&out,&a.data,&steps,&n,&cfg,&queue,&second};
                CHECK(cuMemcpyDtoDAsync(state,snap,n*sizeof(S),0));
                CHECK(cuEventRecord(ready,0));
                if(packed){
                    CHECK(cuMemsetD32Async(queue,0,1,0));
                    CHECK(cuLaunchKernel(fn[clock][2],(n+31)/32,1,1,32,1,1,0,0,select,nullptr));
                    CHECK(cuLaunchKernel(fn[clock][u+1],(n+31)/32,1,1,32,1,1,0,0,gather,nullptr));
                }else{
                    CHECK(cuLaunchKernel(fn[clock][u],(n+31)/32,1,1,32,1,1,0,0,direct,nullptr));
                }
                CHECK(cuEventRecord(end,0));CHECK(cuEventSynchronize(end));
                if(timed){
                    float ms;
                    CHECK(cuEventElapsedTime(&ms,ready,end));times[u].push_back(ms*1000);
                }
                if(!verify)return;
                if(packed){
                    CHECK(cuMemcpyDtoH(slots.data(),queue,(n+1)*4));
                    assert(slots[0]==eligible);
                    vector<bool> seen(n);
                    for(int j=1;j<=eligible;j++){
                        unsigned i=slots[j];
                        assert(i<n && !seen[i] && arms[0].gold[ids[i%ids.size()]].row[31]==1);
                        seen[i]=true;
                    }
                }
                CHECK(cuMemcpyDtoH(result.data(),out,result.size()*8));
                CHECK(cuMemcpyDtoH(host.data(),state,n*sizeof(S)));
                int rollback=0;
                for(int i=0;i<n;i++){
                    int r=ids[i%ids.size()];
                    auto &g=a.gold[r];
                    I *row=result.data()+32*i,*tr=result.data()+n*32+280*i;
                    auto check=[&](I x,I y,int j){
                        if(x!=y){
                            fprintf(stderr,"Mismatch %s n=%d steps=%d lane=%d r=%d field=%d GPU=%lld CPU=%lld\n",labels[u],n,steps,i,r,j,x,y);
                            abort();
                        }
                    };
                    for(int j=0;j<17;j++)check(host[i][j],steps==16?a.prefix[r][j]:g.row[j],j);
                    for(int j=steps==16?28:0;j<32;j++)check(row[j],g.row[j],j+17);
                    for(int j=steps==16?24:0;j<24+steps;j++)check(tr[j],g.tr[j],j+49);
                    for(int j:{274,275})check(tr[j],g.tr[j],j+49);
                    rollback+=i<countC && row[31]<0;
                }
                if(!active && n==capacity){
                    assert(rollback==357);
                    if(!clock)printf("verified %s %d unique=%d rollback=%d\n",labels[u],steps,countC,rollback);
                }
                if(clock){
                    CHECK(cuMemcpyDtoH(ts.data(),timers,n*(packed?32:16)));
                    int slotsPerDevice=sm*threads/32;
                    printf("lifetime %d %d %s %.4f %.4f\n",active,steps,labels[u],
                           lifetime(ts.data(),n,slotsPerDevice),
                           packed?lifetime(ts.data()+2*n,n,slotsPerDevice):0.);
                }
            };
            for(int it=-8;it<52;it++)for(int j=0;j<4;j++)
                replay((it+8+j)%4,0,it>=0,it==51);
            for(int u=0;u<4;u++){
                auto &t=times[u];
                printf("raw_us %d %d %d %s",n,active,steps,labels[u]);
                for(double x:t)printf(" %.4f",x);
                puts("");
                sort(t.begin(),t.end());
                double med=(t[25]+t[26])/2;
                printf("timing %d %d %d %s %d %.4f %.4f %.4f %.4f %.4f\n",
                    n,active,steps,labels[u],eligible,t[5],med,t[46],n/med,1000*med/n);
                if(n==capacity)for(int rep=0;rep<5;rep++)replay(u,1,false,true);
            }
        }
    }
    puts("PASS");
}
