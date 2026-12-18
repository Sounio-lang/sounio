// Generate just the first C block, preserving absolute sample indices.
// The rank generator starts with ar=0 when label first becomes 2.
#define main original_main
#include "firstC.cpp"
#undef main
int main(){
    int panel,seed,n,stress;
    vector<Y> buf(52*256);
    while(scanf("%d%d%d%d",&panel,&seed,&n,&stress)==4){
        Panel p{0,n,stress,panel,n==250?256:250};
        int i=seed-p.seed(0);
        assert(i>=0 && i<p.lanes);
        p.generate(i,buf.data(),nullptr);
        Stat s;
        for(int t=3;t<=16;t++){
            s.add(buf[t*256+i],buf[(t-1)*256+i],buf[(t+1)*256+i]);
            if(t>=15){
                auto m=s.fit();
                printf("%lld %lld ",m.k,m.j);
            }
        }
        printf("%d %d\n",buf[16*256+i],buf[17*256+i]);
    }
}
