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

constexpr int warm=2;

struct Regime {int percent;bool grouped;};
constexpr Regime cycle[]={{5,false},{90,false},{5,false},{5,true},{90,true},
                          {90,false},{5,false}};

int main(){
    constexpr int num=9,reps=9,passes=warm+reps+1;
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
    int sms,maxThreads;
    CHECK(cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,0));
    CHECK(cuDeviceGetAttribute(&maxThreads,CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,0));
    printf("device %d %d\n",sms,maxThreads);
    auto load=[&](string name,const char *entry="dyn"){
        CUmodule m;
        CUfunction f;
        CHECK(cuModuleLoad(&m,(name+".cubin").c_str()));
        CHECK(cuModuleGetFunction(&f,m,entry));
        return f;
    };
    auto inspect=[&](CUfunction f,string name,int threads){
        int blocks,regs,smem,local;
        CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,f,threads,0));
        CHECK(cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,f));
        CHECK(cuFuncGetAttribute(&smem,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,f));
        CHECK(cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,f));
        assert(blocks>0);
        printf("resources %s %d %d %d %d %d\n",name.c_str(),threads,regs,smem,local,blocks);
        return sms*blocks;
    };
    CUfunction fused=load("Fused"),gated[6],persistent[num][2];
    inspect(fused,"Fused",128);
    int k=0;
    for(string name:{"GateMax","GateSelect","GateGatherMax","GateMax16","GateSelect16","GateGatherMax16"}){
        gated[k]=load(name);
        inspect(gated[k++],name,32);
    }
    // W32, B, Serial, Limited, D, W58, Lagged, W116, W232.
    constexpr int widths[num]={32,0,0,0,0,58,0,116,232};
    CUfunction window[num][2]{},rescue[2];
    int grid[2][2]{};
    CUfunction directD[2][2];
    for(int ctrl:{0,1}){
        string suffix=ctrl?"":"16";
        directD[ctrl][0]=load("Select"+suffix);
        directD[ctrl][1]=load("GatherMax"+suffix);
        for(int gate:{0,1}){
            string name=(gate?"Guard":"T64_")+to_string(ctrl?250:16)+(gate?"":"_128");
            persistent[gate][ctrl]=load(name);
            grid[gate][ctrl]=inspect(persistent[gate][ctrl],name,64);
        }
    }
    CUfunction publish=load("Publish"),spec[2][5];
    for(int ctrl:{0,1}){
        int op=0;
        for(string tag:{"StartB","StartD","RetryB","RetryD","FinishD"}){
            string name=tag+to_string(ctrl?250:16);
            auto f=spec[ctrl][op++]=load(name);
            bool b=tag.back()=='B';
            int capacity=inspect(f,name,b?64:32);
            if(b)assert(capacity==grid[1][ctrl]);
        }
    }
    CUfunction wave[2],resume[2];
    assert(sms==58);
    for(int c:{0,1}){
        string suffix=to_string(c?250:16);
        rescue[c]=load("Rescue"+suffix);
        assert(inspect(rescue[c],"Rescue"+suffix,64)==grid[1][c]);
        for(int u:{0,5,7,8}){
            auto name="W"+to_string(widths[u])+"_"+suffix;
            window[u][c]=load(name);
            assert(inspect(window[u][c],name,64)==grid[1][c]);
        }
        wave[c]=load("Wave"+suffix);
        resume[c]=load("Resume"+suffix);
        assert(inspect(wave[c],"Wave"+suffix,64)>=sms);
        assert(inspect(resume[c],"Resume"+suffix,64)==grid[1][c]);
    }
    LOAD(cuStreamCreate);LOAD(cuStreamWaitEvent);
    CUstream probe;
    CUevent forked,published;
    CHECK(cuStreamCreate(&probe,CU_STREAM_NON_BLOCKING));
    CHECK(cuEventCreate(&forked,CU_EVENT_DISABLE_TIMING));
    CHECK(cuEventCreate(&published,CU_EVENT_DISABLE_TIMING));
    CUdeviceptr scratch,bqueue,history[num]{},next[num]{};
    CHECK(cuMemAlloc(&scratch,65536*80*8));
    CHECK(cuMemAlloc(&bqueue,1025*4));
    for(int u:{0,3,5,6,7,8}){
        CHECK(cuMemAlloc(&history[u],4));CHECK(cuMemAlloc(&next[u],4));
    }
    unsigned last=0;

    CUstream stream;
    CHECK(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    CUdeviceptr record,smallCounts;
    CHECK(cuMemAlloc(&record,48));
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
    mt19937 rng(20601943);
    auto batch=[&](int n,int dwell,int phase,int age,bool gradual,int steps){
        bool control=steps==250;
        int cfg=5124,stride=control?280:48,offset=control?275:41;
        assert(n*(32+stride)<=limit*80 && n%32==0);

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

        unsigned tile[1024]{};
        for(int w=0;w<n/32;w++){
            int live=0;
            for(int j=0;j<32;j++)live+=arms[0].gold[ids[32*w+j]].row[31]==1;
            tile[w/2]+=live+512*(live>0);
        }
        vector<vector<double>> times(num);
        vector<int> compact(num);
        void *args[]={&state,&out,&a.data,&steps,&n,&cfg,&queue,&record};
        void *probeArgs[]={&state,&out,&a.data,&steps,&n,&cfg,&smallCounts,&record};
        // Replay all arms from the same previous-batch decision. Only the
        // final audit advances GPU history. No readback selects a live arm.
        if(control || (phase==0 && age==0)){
            for(int u:{0,3,5,6,7,8})CHECK(cuMemsetD32Async(history[u],0,1,stream));
            last=0;
        }
        unsigned prediction=last;
        for(int it=control?passes-1:0;it<passes+4*int(control);it++)for(int j=0;j<num;j++){
            int u=(it+j+phase+age+4)%num;
            int trial=it-passes;
            int force=trial<0?-1:trial%2;
            bool concurrent=u==0 || u==3 || u>=5;
            if(force>=0 && trial>=(concurrent?4:u==2?2:0))continue;
            unsigned guess=!concurrent?0u:trial>=0?unsigned(trial/2):prediction;
            bool verify=it>=passes-1,live=u==2 || concurrent,hybrid=live;
            // Host predictions are used for verification and the diagnostic arm only.
            bool packed=u==4 || (u!=1 && (force>=0?force:fields[0]));
            bool reg=u==1 || (hybrid && !packed);
            int threads=64,tiles=n/threads;
            unsigned cut=1,audit=verify;
            void *residentArgs[]={&state,&out,&a.data,&steps,&n,&cfg,&queue,&record,&cut,&audit};
            void *pubArgs[]={&snap,&scratch,&a.data,&steps,&n,&cfg,&smallCounts,&record,&force};
            void *bArgs[]={&state,&out,&a.data,&steps,&n,&cfg,&bqueue,&record,&cut,&audit,&snap};
            void *dArgs[]={&state,&out,&a.data,&steps,&n,&cfg,&queue,&record,&snap};
            auto kernel=[&](CUfunction f,int blocks,int threads,void **params){
                CHECK(cuLaunchKernel(f,blocks,1,1,threads,1,1,0,stream,params,nullptr));
            };
            if(verify){
                CHECK(cuMemsetD32Async(out,0xdeadbeef,n*(32+stride)*2,stream));
                CHECK(cuMemsetD32Async(queue,0xdeadbeef,tiles+1,stream));
            }
            if(verify && concurrent)CHECK(cuMemsetD32Async(bqueue,0xdeadbeef,1025,stream));
            CHECK(cuMemcpyDtoDAsync(state,snap,n*sizeof(S),stream));
            CHECK(cuEventRecord(ready,stream));
            if(concurrent){
                CHECK(cuMemsetD32Async(record,0,12,stream));
                CHECK(cuMemsetD32Async(smallCounts,0,4,stream));
                {
                    if(control && trial>=0)CHECK(cuMemsetD32Async(record+8,guess,1,stream));
                    else CHECK(cuMemcpyDtoDAsync(record+8,history[u],4,stream));
                }
                CHECK(cuEventRecord(forked,stream));
                CHECK(cuStreamWaitEvent(probe,forked,0));
                CHECK(cuLaunchKernel(publish,1,1,1,128,1,1,0,probe,pubArgs,nullptr));
                CHECK(cuEventRecord(published,probe));
                CHECK(cuMemsetD32Async(bqueue,0,1,stream));
                CHECK(cuMemsetD32Async(queue,0,1,stream));
                auto op=spec[control];
                if(u==3)kernel(wave[control],sms,64,bArgs);
                else kernel(widths[u]?window[u][control]:op[0],grid[1][control],64,bArgs);
                kernel(op[1],n/32,32,dArgs);
                CHECK(cuStreamWaitEvent(stream,published,0));
                kernel(u==3?resume[control]:widths[u]?rescue[control]:op[2],grid[1][control],64,bArgs);
                kernel(op[3],n/32,32,dArgs);
                kernel(op[4],n/32,32,dArgs);
                CHECK(cuMemcpyDtoDAsync(next[u],record,4,stream));
            }else{
                if(live){
                    CHECK(cuMemsetD32Async(record,0,8,stream));
                    CHECK(cuMemsetD32Async(smallCounts,0,4,stream));
                    kernel(fused,1,128,probeArgs);
                    if(force>=0)CHECK(cuMemsetD32Async(record,force,1,stream));
                }
                CHECK(cuMemsetD32Async(queue,0,1,stream));
                if(u==1 || hybrid)
                    kernel(persistent[hybrid][control],grid[hybrid][control],threads,residentArgs);
                if(u==0 || hybrid){
                    for(int f=hybrid?1:0;f<3;f++)kernel(gated[(control?0:3)+f],n/32,32,args);
                }else if(u==4){
                    for(auto f:directD[control])kernel(f,n/32,32,args);
                }
            }
            CHECK(cuEventRecord(end,stream));CHECK(cuEventSynchronize(end));
            if(it>=warm && !verify){
                float ms;CHECK(cuEventElapsedTime(&ms,ready,end));times[u].push_back(ms*1000.);
            }
            if(!verify)continue;
            if(reg){
                CHECK(cuMemcpyDtoH(slots.data(),concurrent?bqueue:queue,(tiles+1)*4));
                if(!widths[u])assert(slots[0]==tiles+grid[hybrid][control]);

                compact[u]=0;
                for(int k=0;k<tiles;k++){
                    unsigned saved=tile[k]/512-((tile[k]%512+31)/32);
                    compact[u]+=saved>=cut;
                    assert(slots[k+1]==tile[k]+65536*(saved>=cut));
                }
            }
            if(live){
                unsigned rec[12],actual[4];
                CHECK(cuMemcpyDtoH(rec,record,sizeof rec));
                CHECK(cuMemcpyDtoH(actual,smallCounts,sizeof actual));
                assert(rec[0]==unsigned(packed));
                if(concurrent){
                    assert(rec[2]==guess && rec[8]==1+rec[0]);
                    assert(rec[9]==(guess==rec[0]?2:rec[0]));
                    if(widths[u]){
                        unsigned issued;
                        CHECK(cuMemcpyDtoH(&issued,bqueue,4));
                        unsigned blocks=grid[1][control], retired=rec[10];
                        assert(retired<=blocks);
                        if(packed)assert(issued==min(rec[11],unsigned(widths[u])));
                        else assert(issued==tiles+blocks+(retired?blocks-retired:0));
                        if(guess)assert(!retired && !rec[11]);
                        printf("claims %d %u %u %u %u %u %u\n",widths[u],guess,rec[0],issued,retired,rec[11],control);
                    }
                    if(!control)swap(history[u],next[u]);
                    if(u==3 && packed){
                        unsigned counter;
                        CHECK(cuMemcpyDtoH(&counter,bqueue,4));
                        assert(counter==(guess==0?unsigned(sms):0u));
                    }
                }
                for(int k:{5,6,7})assert(rec[k]==fields[k]);
                for(int k=0;k<4;k++)assert(actual[k]==expected[k]);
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
                int expectedRoll=0;
                for(int r:mixed)expectedRoll+=a.gold[r].row[31]<0;
                assert(rollback==expectedRoll && rollback>0);
                if(mixed.size()==countC)assert(rollback==357);
                printf("rollback %u %d %zu %d %d %d %d\n",guess,force,mixed.size(),u,steps,reg?compact[u]:int(packed),rollback);
            }
        }
        if(control)return;
        printf("batch %d %d %d %d %d %d %d %d %u %u %u",gradual,dwell,phase,age,pct4,group4,eligible,warps,fields[0],fields[5],fields[6]);
        last=fields[0];

        if(!fields[0])assert(compact[0]==compact[1] && compact[1]==compact[2] && compact[2]==compact[3]);
        if(!fields[0])assert(compact[1]==compact[5] && compact[1]==compact[6] && compact[1]==compact[7] && compact[1]==compact[8]);
        printf(" %d %u",compact[1],prediction);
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
