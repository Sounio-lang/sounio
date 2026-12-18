#define main previous_main
#include "injected.cpp"
#undef main

int main(int argc,char **argv){
    Panel p{0,250,0,208,256};
    int i=225575395-p.seed(0);
    assert(i>=0 && i<256);
    vector<Y> data(368*252*256);
    p.generate(i,data.data(),nullptr);
    S state{};
    model_id=2;
    for(int w=0;w<288;w++){
        Audit a;
        run(state,data.data()+w*252*256+i,250,4292,nullptr,a);
    }
    auto tab=data.data()+288*252*256+i;
    Stat st;
    for(int t=3;t<=16;t++){
        st.add(tab[t*256],tab[(t-1)*256],tab[(t+1)*256]);
        if(t>=15 && argc==1){
            Model m=st.fit();
            send(&m,sizeof m);
        }
    }
    if(argc==1)return 0;
    speculative=strcmp(argv[1],"Fixed16")!=0;
    guardedRun=!strcmp(argv[1],"Guard");
    I cfg=speculative?5124:4292,n=250;
    send(&cfg,8);send(&n,8);
    S states[256];
    fill_n(states,256,state);
    send(states,sizeof states);
    Y input[252*256];
    Row result[256]{};
    I tr[256][280]{};
    for(lane=0;lane<256;lane++){
        for(int j=0;j<252;j++)
            input[j*256+lane]=(lane==241 && j>=18)?0:tab[j*256];
        input[lane]=guardedRun?atoi(argv[2]):0;
        Audit audit;
        traceOut=tr[lane];
        result[lane]=run(states[lane],input+lane,250,cfg,nullptr,audit);
    }
    send(input,sizeof input);send(result,sizeof result);send(tr,sizeof tr);
    assert(result[0][19]==(guardedRun?5739080:speculative?11870118:5771201));
    assert(!memcmp(tr[0],tr[241],40*sizeof(I)));
    FILE *f=fopen((string(argv[1])+".csv").c_str(),"w");
    assert(f);
    for(int j=2;j<252;j++)fprintf(f,"%d%c",tab[j*256],j==251?'\n':',');
    for(int l=0;l<=241;l++){
        fprintf(f,"%lld,%lld",result[l][19],result[l][31]);
        for(int j=0;j<274;j++)fprintf(f,",%lld",tr[l][j]);
        fprintf(f,"\n");
    }
    assert(!fclose(f));
}
