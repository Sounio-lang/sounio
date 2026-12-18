#define main original_main
#include "diagnostic.cpp"
#undef main

// Lanes 0..16 use only the prefix. Evaluation runs on a separate pass.
int main(int argc,char** argv){
    assert(argc==3);
    Panel p{0,250,1,707,256};
    int i=748815263-p.seed(0);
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
    for(int t=3;t<=16;t++)st.add(tab[t*256],tab[(t-1)*256],tab[(t+1)*256]);
    auto m=st.fit();
    assert(m.k==11 && m.j==0);
    bool project=!strcmp(argv[1],"prefix");
    speculative=strcmp(argv[2],"Fixed16")!=0;
    bool veto=!strcmp(argv[2],"Rollback");
    forceUndo=veto;
    assert(!project || !veto);
    I cfg=speculative?5124:4292,n=250;
    send(&cfg,8);send(&n,8);
    S states[256];
    fill_n(states,256,state);
    send(states,sizeof states);
    Y input[252*256]{};
    Row result[256]{};
    I tr[256][280]{};
    for(int l=0;l<256;l++){
        Y *b=input+l;
        for(int j=2;j<18;j++)b[j*256]=tab[j*256];
        for(int j=18;j<252;j++){
            if(!project)b[j*256]=tab[j*256];
            else if(j<34){
                if(l==0)b[j*256]=rnd(m.k*b[(j-1)*256],16);
                else b[j*256]=tab[(2+(l-1+j-18)%16)*256];
            }
        }
        traceOut=tr[l];
        Audit audit;
        result[l]=run(states[l],b,250,cfg,nullptr,audit);
        assert(result[l][29]==(speculative?1520289:2893401));
        assert(result[l][30]==2893401);
        assert(result[l][31]==(veto?-1:speculative?1:0));
        if(!project)assert(result[l][19]==(veto?117093485:speculative?132548300:118466597));
        if(veto){
            S fixed=state; Audit other; I ref[280]{}; traceOut=ref;
            run(fixed,b,250,4292,nullptr,other);
            assert(fixed==states[l]);
            for(int j=0;j<274;j++)if(j!=39)assert(ref[j]==tr[l][j]);
        }
    }
    send(input,sizeof input);send(result,sizeof result);send(tr,sizeof tr);
    if(project){
        FILE *b=fopen((string(argv[2])+".bin").c_str(),"wb"); assert(b);
        assert(fwrite(&result[0][29],8,1,b)==1);
        for(int l=0;l<17;l++)for(int t=0;t<16;t++){
            I v[]={input[(18+t)*256+l],tr[l][40+t]};
            assert(fwrite(v,8,2,b)==2);
        }
        assert(!fclose(b));
    }
    FILE *f=fopen((string(argv[1])+argv[2]+".csv").c_str(),"w");
    assert(f);
    for(int l=0;l<(project?17:1);l++){
        for(int j=2;j<252;j++)fprintf(f,"%d,",input[j*256+l]);
        for(int j=0;j<274;j++)fprintf(f,"%lld%c",tr[l][j],j==273?'\n':',');
    }
    assert(!fclose(f));
}
