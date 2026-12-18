#define main previous_main
#include "injected.cpp"
#undef main

int main(int argc,char **argv){
    Panel p{0,4000,1,318,250};
    int i=340918943-p.seed(0);
    assert(i>=0 && i<250);
    vector<Y> data(368*4002*256);
    p.generate(i,data.data(),nullptr);
    S state{};
    model_id=2;
    for(int w=0;w<288;w++){
        Audit a;
        run(state,data.data()+w*4002*256+i,4000,4292,nullptr,a);
    }
    auto tab=data.data()+288*4002*256+i;
    assert(state[14]==13321);
    Stat st;
    for(int t=3;t<=16;t++){
        st.add(tab[t*256],tab[(t-1)*256],tab[(t+1)*256]);
        if(t>=15 && argc==1){
            Model m=st.fit();
            send(&m,sizeof m);
        }
    }
    if(argc==1){
        Audit audit;
        I prefix[]={tab[16*256],tab[17*256],run(state,tab,16,4292,nullptr,audit)[29]};
        send(prefix,sizeof prefix);
        return 0;
    }
    speculative=strcmp(argv[1],"Fixed16")!=0;
    guardedRun=!strcmp(argv[1],"Guard");
    I cfg=speculative?5124:4292,n=4000;
    send(&cfg,8);send(&n,8);
    S states[256];
    fill_n(states,256,state);
    send(states,sizeof states);
    Y input[4002*256]{};
    Row result[256]{};
    I tr[256][280]{};
    for(lane=0;lane<250;lane++){
        for(int j=0;j<4002;j++)
            input[j*256+lane]=(lane==241 && j>=18)?0:tab[j*256];
        input[lane]=guardedRun?atoi(argv[2]):0;
        Audit audit;
        traceOut=tr[lane];
        result[lane]=run(states[lane],input+lane,4000,cfg,nullptr,audit);
    }
    // Encode the offline control schedule only on the diagnostic lane.
    for(int t=16;t<250;t++){
        auto &y=input[(t+2)*256+237];
        assert(abs(y)<4096);
        if(inner[t])y+=8192;
    }
    send(input,sizeof input);send(result,sizeof result);send(tr,sizeof tr);
    assert(result[0][19]==(guardedRun?127260054:speculative?135158478:127352694));
    assert(!memcmp(tr[0],tr[241],40*sizeof(I)));
    if(guardedRun){
        lane=-1;
        S fixed=state; Audit audit; I ref[280]{}; traceOut=ref;
        run(fixed,tab,4000,4292,nullptr,audit);
        assert(fixed==states[0]);
        for(int j=0;j<274;j++)if(j!=39)assert(ref[j]==tr[0][j]);
    }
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
