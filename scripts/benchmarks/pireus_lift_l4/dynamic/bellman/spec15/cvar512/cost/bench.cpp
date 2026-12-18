#include <cuda.h>
#include <dlfcn.h>
#include <chrono>
#include "oracle.hpp"

constexpr int countC=21835,capacity=65536;
struct Fixture { S state; Y samples[252]; };
struct Gold { Row row; I tr[280]; };
using Scores=array<array<I,10>,4>;
vector<Fixture> source(countC);
vector<Scores> scores(countC);
vector<int> mixed,dense;
struct Arm {
    const char *name;
    int k;
    vector<Gold> gold;
    vector<array<Y,2>> meta;
    vector<S> prefix;
    CUdeviceptr data;
};
Arm arms[]={{"Guard",0},{"H16K1",1},{"H16K8",8}};

void prepare(){
    assert(ifstream("inputs",ios::binary).read((char*)source.data(),countC*sizeof(Fixture)));
    assert(ifstream("expected",ios::binary).read((char*)scores.data(),countC*sizeof(Scores)));
    model_id=2; guardArm=speculative=true;
    for(int u=0;u<3;u++){
        auto &arm=arms[u];
        arm.gold.resize(countC);arm.meta.resize(countC);arm.prefix.resize(countC);
        int k=arm.k,h=k?16:1,rollback=0;
        vector<Y> buf(252*256);
        for(int r=0;r<countC;r++){
            auto &f=source[r];
            auto &g=arm.gold[r];
            auto &expected=scores[r][u+1];
            int i=0;
            S *states=&f.state;
            I features[1][8];
            for(int t=0;t<252;t++)buf[t*256]=f.samples[t];
            buf[0]=buf[256]=0;
            {
#include "features.inc"
            }
            arm.meta[r]={buf[0],buf[256]};
            if(k && !buf[0]){
                auto [sum,budget]=risk(f.state,buf.data(),16,k);
                g.tr[274]=sum;g.tr[275]=budget;
                buf[0]=sum>budget;
            }
            S s=f.state;
            Audit audit;
            arm.prefix[r]=s;
            run(arm.prefix[r],buf.data(),16,5124,nullptr,audit);
            traceOut=g.tr;
            g.row=run(s,buf.data(),250,5124,nullptr,audit);
            traceOut=nullptr;
            int col=2;
            for(int j:{25,19,28,29,30,31})assert(g.row[j]==expected[col++]);
            assert(g.tr[274]==expected[8] && g.tr[275]==expected[9]);
            if(!u){
                mixed.push_back(r);
                if(g.row[31]==1)dense.push_back(r);
            }
            if(g.row[31]<0){
                I ref[280]{};
                traceOut=ref;
                S fixed=f.state;
                Audit other;
                auto row=run(fixed,buf.data(),250,4292,nullptr,other);
                traceOut=nullptr;
                assert(row[19]==scores[r][0][3] && fixed==s && row[19]-row[29]==g.row[19]-g.row[29]);
                for(int j=0;j<274;j++)if(j!=39)assert(ref[j]==g.tr[j]);
                rollback++;
            }
        }
        printf("oracle %s C=%d rollback=%d eligible=%zu\n",arm.name,countC,rollback,dense.size());
    }
    assert(dense.size()==486);
}
#define STR1(x) #x
#define STR(x) STR1(x)
#define LOAD(x) auto x=(decltype(&::x))dlsym(lib,STR(x)); if(!x){puts(STR(x));abort();}
#define CHECK(x) do{CUresult rc=(x);if(rc){fprintf(stderr,"%s code=%d\n",#x,rc);abort();}}while(0)
double now(){return chrono::duration<double,milli>(chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc,char**){
    setbuf(stdout,nullptr);
    prepare();
    if(argc>1)return 0;
    double begin=now();
    void *lib=dlopen("libcuda.so.1",RTLD_NOW);
    assert(lib);
    LOAD(cuInit);LOAD(cuDevicePrimaryCtxRetain);LOAD(cuCtxSetCurrent);
    LOAD(cuDeviceGetAttribute);LOAD(cuModuleLoad);LOAD(cuModuleGetFunction);
    LOAD(cuFuncGetAttribute);LOAD(cuOccupancyMaxActiveBlocksPerMultiprocessor);
    LOAD(cuMemAlloc);LOAD(cuMemcpyHtoD);LOAD(cuMemcpyDtoH);LOAD(cuMemcpyDtoDAsync);
    LOAD(cuLaunchKernel);LOAD(cuEventCreate);LOAD(cuEventRecord);
    LOAD(cuEventSynchronize);LOAD(cuEventElapsedTime);
    CUcontext ctx;
    CHECK(cuInit(0));CHECK(cuDevicePrimaryCtxRetain(&ctx,0));CHECK(cuCtxSetCurrent(ctx));
    int sm,threads;
    CHECK(cuDeviceGetAttribute(&sm,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,0));
    CHECK(cuDeviceGetAttribute(&threads,CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,0));
    CUfunction fn[3][2];
    for(int mode=0;mode<3;mode++)for(int stress=0;stress<2;stress++){
        string file=string(stress?"Stress":"Guard")+(mode==2?"Clock":mode?"Grid":"")+".cubin";
        CUmodule m;
        CHECK(cuModuleLoad(&m,file.c_str()));
        auto &f=fn[mode][stress];
        CHECK(cuModuleGetFunction(&f,m,"dyn"));
        int regs,local,blocks;
        CHECK(cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,f));
        CHECK(cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,f));
        CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,f,32,0));
        printf("resource %s regs=%d local=%d warps=%d/%d sm=%d\n",file.c_str(),regs,local,blocks,threads/32,sm);
    }
    CUdeviceptr snap,state,out;
    CHECK(cuMemAlloc(&snap,capacity*sizeof(S)));CHECK(cuMemAlloc(&state,capacity*sizeof(S)));
    CHECK(cuMemAlloc(&out,capacity*312*8));
    for(auto &a:arms)CHECK(cuMemAlloc(&a.data,capacity*252*2));
    CUevent start,ready,end;
    for(auto e:{&start,&ready,&end})CHECK(cuEventCreate(e,0));
    printf("setup_ms %.3f\n",now()-begin);
    for(int n:{1,256,capacity})for(bool active:{false,true}){
        auto &ids=active?dense:mixed;
        int size=max(n,256),eligible=0,warps=0,lastWarp=-1;
        vector<S> host(n);
        vector<Y> tab(size*252);
        vector<I> result(size*312);
        for(int i=0;i<n;i++){
            int r=ids[i%ids.size()];
            host[i]=source[r].state;
            if(arms[0].gold[r].row[31]==1){
                eligible++;
                if(i/32!=lastWarp){warps++;lastWarp=i/32;}
            }
            for(int t=2;t<252;t++)tab[(i/256*252+t)*256+i%256]=source[r].samples[t];
        }
        begin=now();
        CHECK(cuMemcpyHtoD(snap,host.data(),n*sizeof(S)));
        for(auto &a:arms){
            for(int i=0;i<n;i++)for(int t=0;t<2;t++)
                tab[(i/256*252+t)*256+i%256]=a.meta[ids[i%ids.size()]][t];
            CHECK(cuMemcpyHtoD(a.data,tab.data(),tab.size()*2));
        }
        printf("resident n=%d dense=%d eligible=%d triggered_warps=%d upload_ms=%.3f\n",n,active,eligible,warps,now()-begin);
        for(int steps:{16,250}){
            vector<double> times[3],copies;
            int cfg=5124;
            auto replay=[&](int u,int mode,bool timed,bool verify){
                Arm &a=arms[u];
                void *args[]={&state,&out,&a.data,&steps,&n,&cfg};
                CHECK(cuEventRecord(start,0));
                CHECK(cuMemcpyDtoDAsync(state,snap,n*sizeof(S),0));
                CHECK(cuEventRecord(ready,0));
                CHECK(cuLaunchKernel(fn[mode][u!=0],n==1?1:n/32,1,1,32,1,1,0,0,args,nullptr));
                CHECK(cuEventRecord(end,0));CHECK(cuEventSynchronize(end));
                float ms;
                if(timed){
                    CHECK(cuEventElapsedTime(&ms,start,ready));copies.push_back(ms*1000);
                    CHECK(cuEventElapsedTime(&ms,ready,end));times[u].push_back(ms*1000);
                }
                if(!verify)return;
                CHECK(cuMemcpyDtoH(result.data(),out,result.size()*8));
                CHECK(cuMemcpyDtoH(host.data(),state,n*sizeof(S)));
                I lo=0,hi=0,first=0,last=0,total=0;
                for(int i=0;i<n;i++){
                    int r=ids[i%ids.size()];
                    auto &g=a.gold[r];
                    I *row=result.data()+32*i,*tr=result.data()+size*32+280*i;
                    auto check=[&](I x,I y,int j){
                        if(x!=y){
                            fprintf(stderr,"Mismatch %s n=%d steps=%d lane=%d r=%d field=%d GPU=%lld CPU=%lld\n",a.name,n,steps,i,r,j,x,y);
                            abort();
                        }
                    };
                    for(int j=0;j<17;j++)check(host[i][j],steps==16?a.prefix[r][j]:g.row[j],j);
                    for(int j=steps==16?28:0;j<32;j++)check(row[j],g.row[j],j+17);
                    for(int j=steps==16?24:0;j<24+steps;j++)check(tr[j],g.tr[j],j+49);
                    if(u)for(int j:{274,275})check(tr[j],g.tr[j],j+49);
                    if(mode==2){
                        if(i%32==0){lo=tr[278];hi=tr[279];}
                        lo=min(lo,tr[278]);hi=max(hi,tr[279]);
                        if(i%32==31){
                            assert(hi>lo);
                            if(i==31 || lo<first)first=lo;
                            last=max(last,hi);total+=hi-lo;
                        }
                    }
                }
                if(mode==2)printf("lifetime %d %d %s %.4f\n",active,steps,a.name,100.*total/(last-first)/sm/(threads/32));
            };
            int mode=n>256;
            for(int it=-6;it<51;it++)for(int j=0;j<3;j++)
                replay((it+6+j)%3,mode,it>=0,it==50);
            sort(copies.begin(),copies.end());
            for(int u=0;u<3;u++){
                auto &t=times[u];
                printf("raw_us %d %d %d %s",n,active,steps,arms[u].name);
                for(double x:t)printf(" %.4f",x);
                puts("");
                sort(t.begin(),t.end());
                printf("timing %d %d %d %s %.4f %.4f %.4f %.4f %.4f %.4f\n",
                    n,active,steps,arms[u].name,t[5],t[25],t[45],n/t[25],1000*t[25]/n,copies[76]);
                if(mode)for(int rep=0;rep<5;rep++)replay(u,2,false,true);
            }
        }
    }
    puts("PASS");
}
