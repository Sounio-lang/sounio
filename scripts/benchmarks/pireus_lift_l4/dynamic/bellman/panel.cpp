// Replay Fixed16 up to each event, then fork from the same state.
#define main original_main
#include "../oracle.cpp"
#undef main
struct Snapshot { S state; Y samples[4002]; };
static_assert(sizeof(Snapshot)==8144);
static void event(const Panel &p,int i,int w,S s,const Y *y,bool test){
    if(test){
        Snapshot snap{};
        snap.state=s;
        for(int j=0;j<p.n+2;j++)snap.samples[j]=y[j*256];
        assert(fwrite(&snap,sizeof snap,1,stderr)==1);
    }
    auto fork=[&](int arm){
        Audit audit;
        auto copy=s;
        return run(copy,y,p.n,64*arm+4,nullptr,audit);
    };
    Row a=fork(67);
    if(a[25]!=3)return;
    auto dense=fork(72),gram=fork(71);
    int b=4*(1-s[8]);
    I var=s[b+3];
    Model slot{s[b],s[b+1]};
    printf("%d,%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%lld",p.panel,p.seed(i),p.n,p.stress,64<<(i%5),w,var,dense[25],a[19],gram[25],gram[19]);
    Stat stat;
    I start=0;
    for(int t=3;t<=16;t++){
        I x=y[t*256],z=y[(t-1)*256],v=y[(t+1)*256];
        stat.add(x,z,v);
        if(t==8)start=stat.loss(slot);
        if(t<10)continue;
        Row f=fork(t+63);
        I tr=stat.xx+stat.zz,det=stat.xx*stat.zz-sq(stat.xz);
        assert(f[25]==t && tr==f[23] && det==f[24]);
        I innovation=v-rnd(slot.k*x+slot.j*z,16);
        // Movement of the conditional LS optimum relative to the retrieved slot.
        I g1=16*stat.xy-slot.k*stat.xx-slot.j*stat.xz;
        I g2=16*stat.zy-slot.k*stat.xz-slot.j*stat.zz;
        printf(",%lld,%lld,%lld,%lld,%lld,%lld",f[19],tr,det,stat.loss(slot)-start,sq(innovation),abs(g1)+abs(g2));
    }
    puts("");
}
int main(int argc,char **argv){
    assert(argc==4);
    bool test=atoi(argv[3]);
    for(int panel=atoi(argv[1]);panel<=atoi(argv[2]);panel++)
    for(int n:{250,4000})for(int noise=0;noise<2;noise++){
        Panel p{0,n,noise,panel,n==250?256:250};
        vector<Y> buf(368ULL*256*(n+2));
        S states[256]{};
        #pragma omp parallel for
        for(int i=0;i<p.lanes;i++)p.generate(i,buf.data(),nullptr);
        for(int w=0;w<=288;w++){
            auto y=buf.data()+w*(n+2)*256;
            if(w==224 || w==288)for(int i=0;i<p.lanes;i++)event(p,i,w,states[i],y+i,test);
            #pragma omp parallel for
            for(int i=0;i<p.lanes;i++){
                Audit audit;
                run(states[i],y+i,n,4292,nullptr,audit);
            }
        }
    }
}
