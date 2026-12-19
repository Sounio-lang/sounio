#include "sweep_reference.hpp"

// The parent table stores B time minus D time in microseconds.
bool next_path(int n,const unsigned *counts,bool current,double band,int sample=0){
    if(!sample)sample=n;
    double best=1e9,gain=0;
    for(auto p:policy)if(p.n==n){
        double x=p.density-double(counts[0])/sample;
        double y=p.warps-32.*counts[1]/sample;
        if(x*x+y*y<best){best=x*x+y*y;gain=p.gain;}
    }
    assert(best<1e9);
    return gain>band?true:gain < -band?false:current;
}

constexpr int num=6,reps=9,warm=2,passes=warm+reps+1;

struct Regime {int percent;bool grouped;};
constexpr Regime cycle[]={{5,false},{90,false},{5,false},{5,true},{90,true},
                          {90,false},{5,false}};

int main(){
    setbuf(stdout,nullptr);
    ifstream in("policy");
    Point point;
    while(in>>point.n>>point.density>>point.warps>>point.gain)policy.push_back(point);
    assert(policy.size()==418);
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
    CUfunction functions[8];
    int index=0;
    for(string file:{"Max","Select","GatherMax","Max16","Select16","GatherMax16","Probe16","Sentinel"}){
        CUmodule m;
        CHECK(cuModuleLoad(&m,(file+".cubin").c_str()));
        CHECK(cuModuleGetFunction(&functions[index++],m,"dyn"));
    }
    CUfunction gated[7],small,fused;
    index=0;
    for(string name:{"Max","Select","GatherMax","Max16","Select16","GatherMax16","Probe16"}){
        CUmodule m;
        CHECK(cuModuleLoad(&m,("Gate"+name+".cubin").c_str()));
        CHECK(cuModuleGetFunction(&gated[index++],m,"dyn"));
    }
    CUmodule router;
    CHECK(cuModuleLoad(&router,"Route.cubin"));
    CHECK(cuModuleGetFunction(&small,router,"small"));
    CUmodule fusion;
    CHECK(cuModuleLoad(&fusion,"Fused.cubin"));
    CHECK(cuModuleGetFunction(&fused,fusion,"dyn"));
    LOAD(cuStreamCreate);LOAD(cuStreamBeginCapture);LOAD(cuStreamEndCapture);
    LOAD(cuGraphInstantiate);LOAD(cuGraphLaunch);LOAD(cuEventRecordWithFlags);
    CUstream stream;
    CHECK(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    CUgraphExec graphs[2][2]{};
    CUevent stamps[7];
    for(auto &event:stamps)CHECK(cuEventCreate(&event,0));
    CUdeviceptr record,smallCounts;
    CHECK(cuMemAlloc(&record,32));
    CHECK(cuMemAlloc(&smallCounts,16));
    CUdeviceptr snap,state,out,queue;
    CHECK(cuMemAlloc(&snap,limit*sizeof(S)));CHECK(cuMemAlloc(&state,limit*sizeof(S)));
    CHECK(cuMemAlloc(&out,limit*80*8));CHECK(cuMemAlloc(&a.data,limit*252*2));
    CHECK(cuMemAlloc(&queue,(limit+1)*4));
    CUevent ready,end;
    CHECK(cuEventCreate(&ready,0));CHECK(cuEventCreate(&end,0));
    vector<S> host(limit);
    vector<Y> tab(limit*252);
    vector<I> result(limit*80);
    vector<unsigned> slots(limit+1);
    vector<int> cold;
    mt19937 rng(734118);
    auto batch=[&](int n,int dwell,int phase,int age,bool gradual,int steps){
        bool control=steps==250;
        int cfg=5124,stride=control?280:48,offset=control?275:41;
        assert(n*(32+stride)<=limit*80 && n%32==0);
        auto fn=functions+(control?0:3);
        auto regime=cycle[phase];
        int quarter=age<0?age+4:4;
        auto from=cycle[phase?phase-1:0];
        int pct4=(4-quarter)*from.percent+quarter*regime.percent;
        int group4=(4-quarter)*from.grouped+quarter*regime.grouped;
        vector<int> ids;
        if(control){
            for(int i=0;i<n;i++)ids.push_back(mixed[i%mixed.size()]);
        }else{
            int hot=(n*pct4+200)/400;
            int j=rng()%dense.size(),k=rng()%cold.size();
            for(int i=0;i<n;i++)ids.push_back(i<hot?dense[(i+j)%dense.size()]:cold[(i+k)%cold.size()]);
            // Keep the same density in both portions, then scatter the tail.
            int aligned=n*group4/4, alignedHot=(hot*group4+2)/4;
            rotate(ids.begin()+alignedHot,ids.begin()+hot,ids.begin()+hot+aligned-alignedHot);
            shuffle(ids.begin()+aligned,ids.end(),rng);
            vector<int> order(n/32),tmp=ids;
            iota(order.begin(),order.end(),0);
            shuffle(order.begin(),order.end(),rng);
            for(int i=0;i<n;i++)ids[i]=tmp[order[i/32]*32+i%32];
        }
        int eligible=0,warps=0,prior=-1;
        for(int i=0;i<n;i++){
            int r=ids[i];
            host[i]=source[r].state;
            if(arms[0].gold[r].row[31]==1){
                eligible++;
                if(prior!=i/32){prior=i/32;warps++;}
            }
            for(int t=0;t<steps+2;t++)
                tab[(i/256*252+t)*256+i%256]=t<2?a.meta[r][t]:source[r].samples[t];
        }
        CHECK(cuMemcpyHtoD(snap,host.data(),n*sizeof(S)));
        CHECK(cuMemcpyHtoD(a.data,tab.data(),n*252*2));
        unsigned fields[8]{},expected[4]{};
        for(unsigned b=0;b<4;b++){
            unsigned span=n/128,ix=b*span+((b*2654435761u)>>16)%span;
            for(int k=0;k<32;k++)expected[b]+=arms[0].gold[ids[32*ix+k]].row[31]==1;
            fields[5]+=expected[b];fields[6]+=expected[b]>0;
        }
        fields[0]=fields[7]=next_path(n,fields+5,false,0,128);
        void *args[]={&state,&out,&a.data,&steps,&n,&cfg,&queue,&record};
        void *probeArgs[]={&state,&out,&a.data,&steps,&n,&cfg,&smallCounts,&record};
        void *routeArgs[]={&record,&smallCounts};
        // Slots: reset probe, probe (or fused), lookup, reset queue, B, select, gather.
        auto launch=[&](int u,bool profile,bool capture){
            auto mark=[&](int slot){
                if(!profile)return;
                if(capture)CHECK(cuEventRecordWithFlags(stamps[slot],stream,CU_EVENT_RECORD_EXTERNAL));
                else CHECK(cuEventRecord(stamps[slot],stream));
            };
            auto kernel=[&](CUfunction f,int blocks,int threads,void **params){
                CHECK(cuLaunchKernel(f,blocks,1,1,threads,1,1,0,stream,params,nullptr));
            };
            if(u>=2 && u!=3){
                CHECK(cuMemsetD32Async(smallCounts,0,4,stream));mark(0);
                if(u==4)kernel(fused,1,128,probeArgs);
                else kernel(functions[7],4,32,probeArgs);
                mark(1);
                if(u!=4){kernel(small,1,1,routeArgs);mark(2);}
            }
            if(u!=0){CHECK(cuMemsetD32Async(queue,0,1,stream));mark(3);}
            for(int f=0;f<3;f++){
                if(u<2 && (f>0)!=bool(u))continue;
                kernel(u<2?fn[f]:gated[(control?0:3)+f],n/32,32,args);
                mark(4+f);
            }
        };
        for(int profile=0;profile<2;profile++){
            auto &exec=graphs[control][profile];
            if(exec)continue;
            CUgraph graph;
            auto begin=now();
            CHECK(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
            launch(5,profile,true);
            CHECK(cuStreamEndCapture(stream,&graph));
            CHECK(cuGraphInstantiate(&exec,graph,0));
            printf("build_ms %d %d %.6f\n",steps,profile,now()-begin);
        }
        vector<double> times[num];
        constexpr int trials=3;
        double stage[num][trials][7]{};
        for(int it=control?passes-1:0;it<passes+trials;it++)for(int j=0;j<num;j++){
            int u=(it+j)%num;
            bool profile=it>=passes;
            bool verify=it==passes-1 || it==passes+trials-1;
            bool packed=u==1 || (u>=2 && fields[0]);
            if(u==3)CHECK(cuMemcpyHtoD(record,fields,sizeof fields));
            else if(u>=2)CHECK(cuMemsetD32Async(record,0,8,stream));
            CHECK(cuMemcpyDtoDAsync(state,snap,n*sizeof(S),stream));
            CHECK(cuEventRecord(ready,stream));
            if(u==5)CHECK(cuGraphLaunch(graphs[control][profile],stream));
            else launch(u,profile,false);
            CHECK(cuEventRecord(end,stream));CHECK(cuEventSynchronize(end));
            if(profile){
                CUevent prev=ready;
                for(int k=0;k<7;k++){
                    if(k<3 && (u<2 || u==3 || (k==2 && u==4)))continue;
                    if((u==0 && k!=4) || (u==1 && k==4))continue;
                    float ms;
                    CHECK(cuEventElapsedTime(&ms,prev,stamps[k]));
                    stage[u][it-passes][k]=ms*1000.;
                    prev=stamps[k];
                }
            }else if(it>=warm && it<passes-1){
                float ms;CHECK(cuEventElapsedTime(&ms,ready,end));times[u].push_back(ms*1000.);
            }
            if(!verify)continue;
            if(u>=2){
                unsigned rec[8];
                CHECK(cuMemcpyDtoH(rec,record,sizeof rec));
                for(int k:{0,5,6,7})assert(rec[k]==fields[k]);
                if(u!=3){
                    unsigned actual[4];
                    CHECK(cuMemcpyDtoH(actual,smallCounts,sizeof actual));
                    for(int k=0;k<4;k++)assert(actual[k]==expected[k]);
                }
            }
            if(packed){
                CHECK(cuMemcpyDtoH(slots.data(),queue,(eligible+1)*4));
                assert(slots[0]==eligible);
                vector<bool> seen(n);
                for(int k=1;k<=eligible;k++){
                    unsigned i=slots[k];
                    assert(i<n && !seen[i] && arms[0].gold[ids[i]].row[31]==1);
                    seen[i]=true;
                }
            }
            CHECK(cuMemcpyDtoH(result.data(),out,n*(32+stride)*8));
            CHECK(cuMemcpyDtoH(host.data(),state,n*sizeof(S)));
            int rollback=0;
            for(int i=0;i<n;i++){
                int r=ids[i];
                auto &g=a.gold[r];
                I *row=result.data()+32*i,*tr=result.data()+n*32+stride*i;
                for(int k=0;k<17;k++)assert(host[i][k]==(steps==16?a.prefix[r][k]:g.row[k]));
                for(int k=steps==16?28:0;k<32;k++)assert(row[k]==g.row[k]);
                for(int k=steps==16?24:0;k<24+steps;k++)assert(tr[k]==g.tr[k]);
                for(int k:{274,275})assert(tr[steps==16?k-234:k]==g.tr[k]);
                rollback+=i<mixed.size() && row[31]<0;
            }
            if(control){
                assert(rollback==(mixed.size()==countC?357:11));
                printf("rollback %zu %d %d %d %d\n",mixed.size(),u,profile,packed,rollback);
            }
        }
        if(control)return;
        printf("batch %d %d %d %d %d %d %d %d %u %u %u",gradual,dwell,phase,age,pct4,group4,eligible,warps,fields[0],fields[5],fields[6]);
        for(auto &arm:times){
            assert(arm.size()==reps);
            for(double x:arm)printf(" %.3f",x);
        }
        puts("");
        printf("stamp");
        for(auto &arm:stage)for(auto &trial:arm)for(double x:trial)printf(" %.3f",x);
        puts("");
    };
    auto check_full=[&](){batch(65536,0,0,0,false,250);};
    check_full();
    for(auto &arm:arms){arm.gold.clear();arm.prefix.clear();arm.meta.clear();}
    mixed.clear();dense.clear();
    validate_inputs();
    check_full();
    for(int r:mixed)if(arms[0].gold[r].row[31]!=1)cold.push_back(r);
    for(int dwell:{2,4,8,16,32,64})for(bool gradual:{false,true}){
        for(int phase=0;phase<int(size(cycle));phase++)
            for(int age=gradual && phase?-3:0;age<dwell;age++)
                batch(65536,dwell,phase,age,gradual,16);
    }
    puts("PASS");
}
