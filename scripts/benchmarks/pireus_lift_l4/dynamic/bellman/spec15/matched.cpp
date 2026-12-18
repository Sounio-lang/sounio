#define main original_main
#include "spec.cpp"
#undef main
struct Snapshot { S state; Y samples[4002]; };
static_assert(sizeof(Snapshot)==8144);
int main(int argc,char **argv){
    assert(argc==4);
    speculative=atoi(argv[1])==1; model_id=2;
    I cfg=atoi(argv[2])*64+4;
    send(&cfg,8);
    FILE *out=fopen("scores","w");
    assert(out);
    int first=atoi(argv[3]);
    assert(first>=188 && first<=244 && (first-188)%8==0);
    for(int panel=first;panel<first+8;panel++)
    for(int n:{250,4000})for(int noise=0;noise<2;noise++)for(int w:{224,288}){
        Panel p{0,n,noise,panel,n==250?256:250};
        vector<Y> buf((n+2)*256);
        S states[256]{};
        for(int i=0;i<p.lanes;i++){
            Snapshot snap;
            assert(fread(&snap,sizeof snap,1,stdin)==1);
            states[i]=snap.state;
            assert(states[i][15]==w);
            for(int j=0;j<n+2;j++)buf[j*256+i]=snap.samples[j];
        }
        I len=n;
        send(&len,8);
        send(states,sizeof states);
        send(buf.data(),buf.size()*2);
        Row result[256]{};
        static I traces[256][280];
        #pragma omp parallel for
        for(int i=0;i<p.lanes;i++){
            Audit audit;
            auto start=states[i];
            traceOut=traces[i];
            result[i]=run(states[i],buf.data()+i,n,cfg,nullptr,audit);
            if(speculative && result[i][31]){
                I control[280]{};
                traceOut=control;
                Audit other;
                bool reject=result[i][31]<0;
                // Compare accepted to unmodified Late15 via the separate launch.
                // For rejection verify Fixed16 word by word, including the suffix.
                Row fixed=run(start,buf.data()+i,n,4292,nullptr,other);
                assert(fixed[25]==3 && fixed[29]==result[i][30]);
                assert(reject==(result[i][29]>=fixed[29]));
                if(reject){
                    assert(states[i]==start);
                    for(int k=0;k<274;k++)if(k!=24+15)assert(control[k]==traces[i][k]);
                    assert(result[i][19]-fixed[19]==result[i][29]-fixed[29]);
                }
            }
            traceOut=nullptr;
        }
        send(result,sizeof result);
        send(traces,sizeof traces);
        for(int i=0;i<p.lanes;i++)
            fprintf(out,"%d,%d,%lld,%lld,%lld,%lld,%lld,%lld\n",p.seed(i),w,
                    result[i][25],result[i][19],result[i][28],result[i][29],result[i][30],result[i][31]);
    }
    assert(fgetc(stdin)==EOF);
    assert(!fclose(out));
}
