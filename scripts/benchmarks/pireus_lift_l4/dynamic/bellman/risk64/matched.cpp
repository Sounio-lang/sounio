#define main original_main
#include "special.cpp"
#undef main
struct Snapshot { S state; Y samples[4002]; };
static_assert(sizeof(Snapshot)==8144);
int main(int argc,char **argv){
    assert(argc==4);
    model_id=atoi(argv[1]);
    I cfg=atoi(argv[2])*64+4;
    send(&cfg,8);
    FILE *out=fopen("scores","w");
    assert(out);
    int first=atoi(argv[3]);
    assert(first>=124 && first<=180 && (first-124)%8==0);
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
        #pragma omp parallel for
        for(int i=0;i<p.lanes;i++){
            Audit audit;
            result[i]=run(states[i],buf.data()+i,n,cfg,nullptr,audit);
        }
        send(result,sizeof result);
        for(int i=0;i<p.lanes;i++)
            fprintf(out,"%d,%d,%lld,%lld\n",p.seed(i),w,result[i][25],result[i][19]);
    }
    assert(fgetc(stdin)==EOF);
    assert(!fclose(out));
}
