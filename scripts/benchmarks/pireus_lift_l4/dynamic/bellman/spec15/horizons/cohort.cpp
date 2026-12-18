#define main old_main
#include "stream.cpp"
#undef main

struct Case { int panel,seed,n,stress; I fixed,spec,saved; };
int main(){
    vector<Case> rows;
    Case c;
    while(scanf("%d%d%d%d%lld%lld%lld",&c.panel,&c.seed,&c.n,&c.stress,
                &c.fixed,&c.spec,&c.saved)==7)rows.push_back(c);
    assert(rows.size()==514);
    speculative=true;
    model_id=2;
    #pragma omp parallel for schedule(dynamic) ordered
    for(int r=0;r<int(rows.size());r++){
        auto [panel,seed,n,stress,fixed,spec,saved]=rows[r];
        Panel p{0,n,stress,panel,n==250?256:250};
        int i=seed-p.seed(0);
        assert(i>=0 && i<p.lanes);
        vector<Y> buf((n+2)*256);
        S state{};
        p.generate(i,buf.data(),nullptr,state);
        Y *tab=buf.data()+i;
        auto runPair=[&](int size,I *f,I *s){
            S a=state,b=state;
            Audit x,y;
            traceOut=f;
            auto ref=run(a,tab,size,4292,nullptr,x);
            traceOut=s;
            auto test=run(b,tab,size,5124,nullptr,y);
            traceOut=nullptr;
            assert(test[31]==1 && ref[29]-test[29]==saved);
            if(size==250)assert(ref[19]==fixed && test[19]==spec);
        };
        I f[280]{},s[280]{};
        runPair(250,f,s);
        I stats[4][4]{};
        for(int lane=0;lane<=16;lane++){
            for(int j=18;j<34;j++){
                tab[j*256]=lane?tab[(2+(lane-1+j-18)%16)*256]:
                    rnd(f[17]*tab[(j-1)*256]+f[18]*tab[(j-2)*256],16);
            }
            runPair(32,f,s);
            I e=0,d=0;
            int idx=0;
            for(int t=0;t<16;t++){
                I y=tab[(18+t)*256],a=f[40+t],b=s[40+t];
                e+=sq(b-a);
                d+=sq(y-b)-sq(y-a);
                if(t+1==(2<<idx)){
                    auto &q=stats[idx++];
                    if(!lane)q[0]=e;
                    else {
                        q[1]=max(q[1],e);
                        q[2]+=d;
                        q[3]+=d>saved;
                    }
                }
            }
        }
        #pragma omp ordered
        {
            for(int idx=0;idx<4;idx++){
                auto &q=stats[idx];
                printf("%d,%d,%lld,%lld,%lld,%lld,%lld,%lld\n",seed,2<<idx,saved,
                       fixed-saved-spec,q[0],q[1],q[2],q[3]);
            }
        }
    }
}
