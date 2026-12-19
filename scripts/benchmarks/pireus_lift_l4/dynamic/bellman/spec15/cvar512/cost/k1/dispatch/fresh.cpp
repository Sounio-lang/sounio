#define main old_main
#include "stream.cpp"
#undef main

struct Record { I seed; S state; Y samples[252]; };
int main(int argc,char**argv){
    assert(argc==2);
    model_id=2;
    int start=atoi(argv[1]);
    vector<Record> events(4*1012);
    #pragma omp parallel for schedule(dynamic,4)
    for(int r=0;r<int(events.size());r++){
        int index=r%506;
        int n=index<250?4000:250,i=index<250?index:index-250;
        Panel p{0,n,(r/506)%2,start+r/1012,n==250?256:250};
        vector<Y> buf((n+2)*256);
        S s{};
        p.generate(i,buf.data(),nullptr,s);
        assert(s[15]==288);
        S copy=s;
        Audit audit;
        if(run(copy,buf.data()+i,n,4292,nullptr,audit)[25]!=3)continue;
        auto &event=events[r];
        event.seed=p.seed(i);
        event.state=s;
        for(int j=0;j<252;j++)event.samples[j]=buf[j*256+i];
    }
    for(auto &e:events)if(e.seed)send(&e,sizeof e);
}
