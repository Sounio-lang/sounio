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

constexpr int num=7,reps=9,warm=2,passes=warm+reps+1;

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

    CUfunction probes[2][2],resume[2][2][3];
    auto load=[&](string name,const char *entry="dyn"){
        CUmodule m;
        CUfunction f;
        CHECK(cuModuleLoad(&m,(name+".cubin").c_str()));
        CHECK(cuModuleGetFunction(&f,m,entry));
        return f;
    };
    fused=load("Fused");
    small=load("NewLookup","small");
    for(int full:{0,1})for(int control:{0,1}){
        string tag=full?"NewCommon":"NewSample",suffix=control?"":"16";
        probes[full][control]=load(tag+suffix);
        int k=0;
        for(string op:{"Max","Select","GatherMax"})
            resume[full][control][k++]=load(tag+op+suffix);
    }
    LOAD(cuStreamCreate);
    CUstream stream;
    CHECK(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    CUdeviceptr checkpt;
    CHECK(cuMemAlloc(&checkpt,65536*30*8));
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

        unsigned exact[2]={unsigned(eligible),unsigned(warps)};
        bool allPath=next_path(n,exact,false,0);
        void *args[]={&state,&out,&a.data,&steps,&n,&cfg,&queue,&record,&checkpt};
        void *probeArgs[]={&state,&out,&a.data,&steps,&n,&cfg,&smallCounts,&record,&checkpt};
        vector<double> times[num];
        for(int it=control?passes-1:0;it<passes;it++)for(int j=0;j<num;j++){
            int u=(it+j)%num;
            bool verify=it==passes-1,full=u>=4;
            unsigned forcePath=u>=5?u-5:2;
            bool packed=u<2?u:(full?(u==4?allPath:forcePath):fields[0]);
            void *routeArgs[]={&record,&smallCounts,&forcePath};
            auto kernel=[&](CUfunction f,int blocks,int threads,void **params){
                CHECK(cuLaunchKernel(f,blocks,1,1,threads,1,1,0,stream,params,nullptr));
            };
            if(verify){
                CHECK(cuMemsetD32Async(out,0xdeadbeef,n*(32+stride)*2,stream));
                CHECK(cuMemsetD32Async(checkpt,0xdeadbeef,n*60,stream));
            }
            CHECK(cuMemsetD32Async(record,0,8,stream));
            CHECK(cuMemcpyDtoDAsync(state,snap,n*sizeof(S),stream));
            CHECK(cuEventRecord(ready,stream));
            if(u>=2){
                CHECK(cuMemsetD32Async(smallCounts,0,4,stream));
                kernel(u==2?fused:probes[full][control],full?n/32:1,full?32:128,probeArgs);
                if(full)kernel(small,1,1,routeArgs);
            }
            if(u!=0)CHECK(cuMemsetD32Async(queue,0,1,stream));
            for(int f=0;f<3;f++){
                if(u<2 && (f>0)!=bool(u))continue;
                kernel(u<2?fn[f]:u==2?gated[(control?0:3)+f]:resume[full][control][f],n/32,32,args);
            }
            CHECK(cuEventRecord(end,stream));CHECK(cuEventSynchronize(end));
            if(it>=warm && !verify){
                float ms;CHECK(cuEventElapsedTime(&ms,ready,end));times[u].push_back(ms*1000.);
            }
            if(!verify)continue;
            if(u>=2){
                unsigned rec[8],actual[4];
                CHECK(cuMemcpyDtoH(rec,record,sizeof rec));
                CHECK(cuMemcpyDtoH(actual,smallCounts,sizeof actual));
                assert(rec[0]==packed && rec[7]==(full?allPath:fields[0]));
                for(int k=0;k<(full?2:4);k++)assert(actual[k]==(full?exact[k]:expected[k]));
                for(int k:{5,6})assert(rec[k]==(full?exact[k-5]:fields[k]));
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
                printf("rollback %zu %d %d %d %d\n",mixed.size(),u,steps,packed,rollback);
            }
        }
        if(control)return;
        printf("batch %d %d %d %d %d %d %d %d %u %u %u",gradual,dwell,phase,age,pct4,group4,eligible,warps,fields[0],fields[5],fields[6]);
        printf(" %d",allPath);
        for(auto &arm:times){
            assert(arm.size()==reps);
            for(double x:arm)printf(" %.3f",x);
        }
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
