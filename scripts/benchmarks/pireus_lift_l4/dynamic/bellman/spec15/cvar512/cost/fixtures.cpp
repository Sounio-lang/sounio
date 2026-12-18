#define main old_main
#include "stream.cpp"
#undef main
struct Case {int panel,seed,n,stress;};
int main(){
    vector<Case> rows;
    Case c;
    while(scanf("%d%d%d%d",&c.panel,&c.seed,&c.n,&c.stress)==4)rows.push_back(c);
    assert(rows.size()==21835);
    model_id=2;
    #pragma omp parallel for schedule(dynamic,8) ordered
    for(int r=0;r<int(rows.size());r++){
        auto [panel,seed,n,stress]=rows[r];
        Panel p{0,n,stress,panel,n==250?256:250};
        int i=seed-p.seed(0);
        assert(i>=0 && i<p.lanes);
        vector<Y> buf((n+2)*256);
        S s{};
        p.generate(i,buf.data(),nullptr,s);
        assert(s[15]==288);
        Y samples[252];
        for(int t=0;t<252;t++)samples[t]=buf[t*256+i];
        #pragma omp ordered
        {
            send(&s,sizeof s);send(samples,sizeof samples);
        }
    }
}
