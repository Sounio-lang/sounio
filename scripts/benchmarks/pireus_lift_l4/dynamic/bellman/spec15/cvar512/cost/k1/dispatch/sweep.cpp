#include "reference.hpp"
#include <random>
#include <numeric>

constexpr int limit=262144;
struct Point { int n; double density,warps,gain; };
vector<Point> policy;

// Nearest measured point in the space of eligible-lane and active-warp fractions.
bool choose(int n,const unsigned *counts){
    int e=0,w=0;
    for(int i=0;i<128;i++){e+=counts[i];w+=counts[i]>0;}
    double best=1e9,delta=0;
    for(auto p:policy)if(p.n==n){
        double x=p.density-e/4096.,y=p.warps-w/128.;
        if(x*x+y*y<best){best=x*x+y*y;delta=p.gain;}
    }
    assert(best<1e9);
    return delta>0;
}

struct Fresh { I seed; Fixture f; };
void validate_inputs(){
    model_id=2;guardArm=speculative=true;
    vector<Y> buf(252*256);
    ifstream in("fresh",ios::binary);
    Fresh rec;
    int roll=0;
    I last=0;
    while(in.read((char*)&rec,sizeof rec)){
        assert(rec.seed>last && rec.f.state[15]==288);
        last=rec.seed;
        int r=mixed.size();
        assert(r<countC);
        source[r]=rec.f;
        for(int t=2;t<252;t++)buf[t*256]=rec.f.samples[t];
        buf[0]=buf[256]=0;
        int i=0,k=1,h=16;
        S *states=&rec.f.state;
        I features[1][8];
        {
#include "features.inc"
        }
        auto &a=arms[1];
        a.meta.push_back({buf[0],buf[256]});
        Audit audit;
        S s=rec.f.state;
        Row guard=run(s,buf.data(),250,5124,nullptr,audit);
        arms[0].gold.emplace_back();
        arms[0].gold.back().row=guard;
        mixed.push_back(r);
        if(guard[31]==1)dense.push_back(r);
        a.gold.emplace_back();
        auto &g=a.gold.back();
        if(!buf[0]){
            auto [sum,budget]=risk(rec.f.state,buf.data(),16,1);
            g.tr[274]=sum;g.tr[275]=budget;
            buf[0]=sum>budget;
        }
        s=rec.f.state;
        run(s,buf.data(),16,5124,nullptr,audit);
        a.prefix.push_back(s);
        s=rec.f.state;traceOut=g.tr;
        g.row=run(s,buf.data(),250,5124,nullptr,audit);
        traceOut=nullptr;
        if(g.row[31]<0){
            I ref[280]{};
            S fixed=rec.f.state;
            traceOut=ref;
            auto row=run(fixed,buf.data(),250,4292,nullptr,audit);
            traceOut=nullptr;
            assert(fixed==s && row[19]-row[29]==g.row[19]-g.row[29]);
            for(int j=0;j<274;j++)if(j!=39)assert(ref[j]==g.tr[j]);
            roll++;
        }
    }
    assert(in.eof() && !dense.empty() && roll>0);
    printf("fresh %zu eligible=%zu rollback=%d\n",mixed.size(),dense.size(),roll);
}

int main(int argc,char **argv){
    setbuf(stdout,nullptr);
    bool test=string(argv[1])=="test";
    if(test){
        ifstream in("policy");
        Point p;
        while(in>>p.n>>p.density>>p.warps>>p.gain)policy.push_back(p);
        assert(!policy.empty());
        validate_inputs();
    }else prepare();
    vector<int> cold;
    for(int r:mixed)if(arms[0].gold[r].row[31]!=1)cold.push_back(r);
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
    CUfunction functions[7];
    int index=0;
    for(string file:{"Max","Select","GatherMax","Max16","Select16","GatherMax16","Probe16"}){
        CUmodule m;
        CHECK(cuModuleLoad(&m,(file+".cubin").c_str()));
        CHECK(cuModuleGetFunction(&functions[index++],m,"dyn"));
    }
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
    vector<int> densities=test?vector<int>{2,7,18,40,85,160,280,420,580,820,980}:
        vector<int>{1,3,5,10,22,30,50,75,100,150,200,250,300,400,500,600,750,900,1000};
    mt19937 rng(test?918532:71329);
    auto cell=[&](int n,int permille,int group,int steps){
        int cfg=5124;
        auto fn=functions+(steps==16?3:0);
        int stride=steps==16?48:280;
        assert(n*(32+stride)<=limit*80);
        vector<int> ids;
        if(permille<0){
            for(int i=0;i<n;i++)ids.push_back(mixed[i%mixed.size()]);
        }else{
            int hot=max(1,(n*permille+500)/1000);
            int offset=rng()%dense.size(),other=rng()%cold.size();
            for(int i=0;i<n;i++)ids.push_back(i<hot?dense[(i+offset)%dense.size()]:cold[(i+other)%cold.size()]);
            if(group){
                vector<int> order(n/32),tmp=ids;
                iota(order.begin(),order.end(),0);
                shuffle(order.begin(),order.end(),rng);
                for(int i=0;i<n;i++)ids[i]=tmp[order[i/32]*32+i%32];
            }else shuffle(ids.begin(),ids.end(),rng);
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
        void *args[]={&state,&out,&a.data,&steps,&n,&cfg,&queue};
        bool probe=false;
        for(auto p:policy)if(steps==16 && p.n==n && p.gain>70 && n>=4096)probe=true;
        int choice=-1;
        vector<double> t[3];
        int armsN=test?3:2;
        for(int it=-3;it<=15;it++)for(int j=0;j<armsN;j++){
            int u=(it+3+j)%armsN;
            CHECK(cuMemcpyDtoDAsync(state,snap,n*sizeof(S),0));
            CHECK(cuEventRecord(ready,0));
            bool packed=u==1;
            if(u==2 && probe){
                unsigned count[128];
                CHECK(cuMemsetD32Async(queue,0,128,0));
                CHECK(cuLaunchKernel(fn[3],128,1,1,32,1,1,0,0,args,nullptr));
                CHECK(cuMemcpyDtoH(count,queue,sizeof count));
                packed=choose(n,count);
                if(it==15)for(unsigned b=0;b<128;b++){
                    unsigned stride=n/4096,ix=b*stride+((b*2654435761u)>>16)%stride;
                    unsigned e=0;
                    for(int k=0;k<32;k++)e+=arms[0].gold[ids[32*ix+k]].row[31]==1;
                    assert(count[b]==e);
                }
            }
            if(u==2){assert(choice==-1 || choice==packed);choice=packed;}
            if(packed){
                CHECK(cuMemsetD32Async(queue,0,1,0));
                for(int f:{1,2})CHECK(cuLaunchKernel(fn[f],n/32,1,1,32,1,1,0,0,args,nullptr));
            }else CHECK(cuLaunchKernel(fn[0],n/32,1,1,32,1,1,0,0,args,nullptr));
            CHECK(cuEventRecord(end,0));CHECK(cuEventSynchronize(end));
            if(it>=0 && it<15){
                float ms;CHECK(cuEventElapsedTime(&ms,ready,end));t[u].push_back(ms*1000.);
            }
            if(it!=15)continue;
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
            if(permille<0 && steps==250)printf("rollback %d %d/%zu\n",u,rollback,mixed.size());
        }
        printf("cell %d %d %d %d %d %d %d %d",n,permille,group,steps,eligible,warps,probe,choice);
        for(int u=0;u<armsN;u++)for(double x:t[u])printf(" %.3f",x);
        puts("");
    };
    cell(65536,-1,0,250);
    for(int n=256;n<=limit;n*=2){
        if(test)cell(n,-1,0,16);
        for(int d:densities)for(int g:{0,1})cell(n,d,g,16);
    }
    puts("PASS");
}
