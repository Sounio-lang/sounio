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
struct History { bool packed[passes][num]{}; };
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
    CUfunction gated[7],small,full,feedback;
    index=0;
    for(string name:{"Max","Select","GatherMax","Max16","Select16","GatherMax16","Probe16"}){
        CUmodule m;
        CHECK(cuModuleLoad(&m,("Gate"+name+".cubin").c_str()));
        CHECK(cuModuleGetFunction(&gated[index++],m,"dyn"));
    }
    CUmodule router;
    CHECK(cuModuleLoad(&router,"Route.cubin"));
    CHECK(cuModuleGetFunction(&small,router,"small"));
    CHECK(cuModuleGetFunction(&full,router,"full"));
    CHECK(cuModuleGetFunction(&feedback,router,"feedback"));
    // Each replay has its own history. The direct arm uses a separate record.
    CUdeviceptr records,smallCounts,fullCounts;
    CHECK(cuMemAlloc(&records,32*(passes+1)));
    CHECK(cuMemAlloc(&smallCounts,4*4));
    CHECK(cuMemAlloc(&fullCounts,128*4));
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
    CUmodule module;
    CUfunction counter;
    CHECK(cuModuleLoad(&module,"count.cubin"));
    CHECK(cuModuleGetFunction(&counter,module,"count"));

    vector<int> cold;
    mt19937 rng(734118);
    auto batch=[&](int n,int dwell,int phase,int age,bool gradual,History &history,int steps,int forced){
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
        int path[num],escalated=0,votes=0,hits=0;
        fill(path,path+num,-1);
        vector<double> t[num];
        if(!phase && !age)CHECK(cuMemsetD32Async(records,0,8*(passes+1),0));
        for(int it=control?passes-1:0;it<passes;it++)for(int j=0;j<num;j++){
            int u=(it+j)%num;
            bool verify=it==passes-1;
            bool packed=u==1;
            CUdeviceptr record=records+32*(u==5?it:passes),stats=record+12;
            if(control && u==5)CHECK(cuMemsetD32Async(record+8,forced,1,0));
            void *args[]={&state,&out,&a.data,&steps,&n,&cfg,&queue,&record};
            void *probeArgs[]={&state,&out,&a.data,&steps,&n,&cfg,&smallCounts,&record};
            void *fullArgs[]={&state,&out,&a.data,&steps,&n,&cfg,&fullCounts,&record};
            void *routeArgs[]={&record,&smallCounts};
            void *fullRoute[]={&record,&fullCounts};
            void *countArgs[]={&out,&stats,&n,&stride,&offset};
            CHECK(cuMemcpyDtoDAsync(state,snap,n*sizeof(S),0));
            CHECK(cuEventRecord(ready,0));
            if(u<4){
                if(u>=2){
                    int width=u==2?128:4;
                    unsigned count[128],sum[2]{};
                    CHECK(cuMemsetD32Async(queue,0,width,0));
                    CHECK(cuLaunchKernel(functions[u==2?6:7],width,1,1,32,1,1,0,0,args,nullptr));
                    CHECK(cuMemcpyDtoH(count,queue,width*sizeof(unsigned)));
                    if(u==2)packed=choose(n,count);
                    else{
                        for(int k=0;k<4;k++){sum[0]+=count[k];sum[1]+=count[k]>0;}
                        packed=next_path(n,sum,false,0,128);
                    }
                }
                if(packed){
                    CHECK(cuMemsetD32Async(queue,0,1,0));
                    for(int f:{1,2})CHECK(cuLaunchKernel(fn[f],n/32,1,1,32,1,1,0,0,args,nullptr));
                }else CHECK(cuLaunchKernel(fn[0],n/32,1,1,32,1,1,0,0,args,nullptr));
            }else{
                CHECK(cuMemsetD32Async(smallCounts,0,4,0));
                CHECK(cuLaunchKernel(functions[7],4,1,1,32,1,1,0,0,probeArgs,nullptr));
                CHECK(cuLaunchKernel(small,1,1,1,1,1,1,0,0,routeArgs,nullptr));
                if(u==5){
                    CHECK(cuMemsetD32Async(fullCounts,0,128,0));
                    CHECK(cuLaunchKernel(gated[6],128,1,1,32,1,1,0,0,fullArgs,nullptr));
                    CHECK(cuLaunchKernel(full,1,1,1,32,1,1,0,0,fullRoute,nullptr));
                }
                CHECK(cuMemsetD32Async(queue,0,1,0));
                for(int f:{0,1,2})
                    CHECK(cuLaunchKernel(gated[(control?0:3)+f],n/32,1,1,32,1,1,0,0,args,nullptr));
                if(u==5){
                    CHECK(cuMemsetD32Async(stats,0,2,0));
                    CHECK(cuLaunchKernel(counter,n/32,1,1,32,1,1,0,0,countArgs,nullptr));
                    CHECK(cuLaunchKernel(feedback,1,1,1,1,1,1,0,0,routeArgs,nullptr));
                }
            }
            CHECK(cuEventRecord(end,0));CHECK(cuEventSynchronize(end));
            if(!verify){
                if(it>=warm){
                    float ms;
                    CHECK(cuEventElapsedTime(&ms,ready,end));t[u].push_back(ms*1000.);
                }
                continue;
            }
            if(u>=4){
                unsigned rec[8];
                CHECK(cuMemcpyDtoH(rec,record,sizeof rec));
                packed=rec[0];
                auto checkSample=[&](int width,CUdeviceptr addr){
                    unsigned data[128],sum[2]{};
                    CHECK(cuMemcpyDtoH(data,addr,width*4));
                    for(unsigned b=0;b<unsigned(width);b++){
                        unsigned span=n/(32*width),ix=b*span+((b*2654435761u)>>16)%span;
                        unsigned e=0;
                        for(int k=0;k<32;k++)e+=arms[0].gold[ids[32*ix+k]].row[31]==1;
                        assert(data[b]==e);
                        sum[0]+=e; sum[1]+=e>0;
                    }
                    if(width==4){
                        votes=sum[0]; hits=sum[1];
                        assert(rec[5]==sum[0] && rec[6]==sum[1]);
                        assert(rec[7]==next_path(n,sum,false,0,128));
                    }else assert(rec[0]==choose(n,data));
                };
                checkSample(4,smallCounts);
                if(u==4)assert(rec[0]==rec[7]);
                else{
                    auto &expected=history.packed[it][u];
                    escalated=rec[1];
                    assert(escalated==(rec[7]!=(control?forced:expected)));
                    if(escalated)checkSample(128,fullCounts);
                    else assert(rec[0]==rec[7]);
                    assert(rec[3]==eligible && rec[4]==warps);
                    expected=next_path(n,rec+3,packed,20);
                    assert(rec[2]==expected);
                }
            }
            path[u]=packed;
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
                printf("rollback %zu %d %d %d\n",mixed.size(),u,path[u],rollback);
            }
        }
        assert(path[3]==path[4]);
        assert(path[5]==(escalated?path[2]:path[4]));
        if(control)return;
        printf("batch %d %d %d %d %d %d %d %d",gradual,dwell,phase,age,pct4,group4,eligible,warps);
        for(int p:path)printf(" %d",p);
        printf(" %d %d %d",votes,hits,escalated);
        for(auto &arm:t){
            assert(arm.size()==reps);
            for(double x:arm)printf(" %.3f",x);
        }
        puts("");
    };
    auto check_full=[&](){
        History h;
        for(int forced:{0,1})batch(65536,0,0,0,false,h,250,forced);
    };
    check_full();
    for(auto &arm:arms){arm.gold.clear();arm.prefix.clear();arm.meta.clear();}
    mixed.clear();dense.clear();
    validate_inputs();
    check_full();
    for(int r:mixed)if(arms[0].gold[r].row[31]!=1)cold.push_back(r);
    for(int dwell:{2,4,8,16,32,64})for(bool gradual:{false,true}){
        History h;
        for(int phase=0;phase<int(size(cycle));phase++)
            for(int age=gradual && phase?-3:0;age<dwell;age++)
                batch(65536,dwell,phase,age,gradual,h,16,-1);
    }
    puts("PASS");
}
