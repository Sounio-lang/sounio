// Secondary CPU replay using the same synthetic signals and AR states.
#define main oracle_cli
#include "../oracle.cpp"
#undef main

int main(){
    puts("window,seed,sse250,tag,crossing,trace,variance,rho,energy_ok,condition_ok");
    for(int n:{250,4000})for(int noiseLevel:{0,1}){
        Panel p{0,n,noiseLevel,7,n==250?256:250};
        vector<Y> table(368ULL*256*(n+2));
        #pragma omp parallel for
        for(int i=0;i<p.lanes;i++){
            p.generate(i,table.data(),nullptr);
            S state{};
            for(int w=0;w<=288;w++){
                auto tab=table.data()+w*256*(n+2)+i;
                S before=state;
                Audit a;
                auto row=run(state,tab,n,71*64+4,nullptr,a);
                if(w!=224 && w!=288)continue;
                int crossing=0,tag=row[25];
                I trace=0,variance=0;
                double rho=0;
                bool energy=false,condition=false;
                if(tag>=10){
                    int o=4*(1-before[8]);
                    variance=before[o+3];
                    I loss=0;
                    Stat g;
                    for(int t=3;t<=16;t++){
                        I x=tab[t*256],z=tab[(t-1)*256],y=tab[(t+1)*256];
                        g.add(x,z,y);
                        if(t>8)loss+=sq(16*y-before[o]*x-before[o+1]*z);
                        if(t<10 || loss<=8192*variance)continue;
                        I tr=g.xx+g.zz,det=g.xx*g.zz-g.xz*g.xz;
                        if(!crossing){
                            crossing=t;
                            trace=tr;
                            rho=tr?4.0*det/(tr*tr):0;
                            energy=tr>=32*variance;
                            condition=rho>=0.5;
                        }
                        bool pass=tr>=32*variance && 8*det>=tr*tr;
                        if(pass || t==16){
                            assert(tag==(pass?t:116));
                            break;
                        }
                    }
                    assert(crossing);
                }
                printf("%d,%d,%lld,%d,%d,%lld,%lld,%.12g,%d,%d\n",w,p.seed(i),row[19],tag,crossing,trace,variance,rho,energy,condition);
            }
        }
    }
}
