"""Derive the six-arm host from the hash-pinned Adaptive-22 runner."""
from pathlib import Path
s=Path('adaptive.cpp').read_text()
def patch(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)

for a,b in [('67215613','73422197'),('53427300','63157100'),('8491730','10257211'),
            ('panel==47145','panel==47330')]:
    patch(a,b)
patch('CHECK(cuMemAlloc(&record,48));','''constexpr int stampWords=9+4*464;
    CHECK(cuMemAlloc(&record,stampWords*8));
    CUfunction stampedProbe=load("ProbeTime"),stampedFlow=load("Flow16Time"),stampedB=load("RiskB16Time");
    inspect(stampedProbe,"ProbeTime",128);
    inspect(stampedFlow,"Flow16Time",64);
    inspect(stampedB,"RiskB16Time",64);''')
patch('auto dispatch=[&](int arm,bool verify){','''bool profile=false;
        const int prerecorded=gold>217200?1:3;
        auto dispatch=[&](int arm,bool verify){
            if(profile)CHECK(cuMemsetD32Async(record+48,0,stampWords*2-12,stream));''')
patch('int variant=arm==2?3:arm;', '''int variant=arm<2?3:arm<4?1:prerecorded;''')
assert s.count('if(arm==3){')==2
s=s.replace('if(arm==3){','if(arm%2){')
patch('variant=ppm>217200?1:3;', 'if(arm==5)variant=ppm>217200?1:3;')
patch('cuLaunchKernel(publish,','cuLaunchKernel(profile?stampedProbe:publish,')
patch('kernel(variant<2?wave[control]:gatedWave[variant-2][control],464,64,bArgs);',
      '''kernel(profile?(variant==1?stampedB:stampedFlow):
                   (variant==1?wave[control]:gatedWave[1][control]),464,64,bArgs);''')
patch('            if(!verify)return ms*1000.;','''            if(profile){
                unsigned long long t[stampWords];
                CHECK(cuMemcpyDtoH(t,record,sizeof t));
                assert(t[6] && t[7]>=t[6] && t[8]>=t[7] && t[4]%4294967296ULL==2);
                printf("stamp %d %d %d %.3f %llu %llu %llu",current,tick,arm,ms*1000.,t[6],t[7],t[8]);
                for(int stage=0;stage<4;stage++){
                    unsigned long long first=~0ULL,last=0;
                    int count=0;
                    for(int i=0;i<464;i++){
                        auto x=t[9+stage*464+i];
                        if(!x)continue;
                        first=min(first,x);last=max(last,x);count++;
                    }
                    if(!stage)assert(count==(variant==1?232:464));
                    printf(" %d %llu %llu",count,count?first:0,last);
                }
                puts("");
            }
            if(!verify)return ms*1000.;''')
patch('v<4;v++)dispatch(v,true);\n            return;', 'v<6;v++)dispatch(v,true);\n            return;')
a=s.index('        int perm[]')
b=s.index('        printf("case ',a)
s=s[:a]+'''        int perm[]={0,1,2,3,4,5};
        shuffle(perm,perm+6,orderSeed);
        const int order[]={0,1,5,2,4,3};
        double times[9][12];
        for(int it=-2;it<12;it++)for(int j=0;j<6;j++){
            int v=perm[(order[j]+it+6)%6];
            double elapsed=dispatch(v,false);
            if(it>=0){
                times[v][it]=elapsed;
                if(v%2)times[6+v/2][it]=forecastUs;
            }
        }
        for(int v=0;v<6;v++)dispatch(v,true);
        if(fields[0]){
            profile=true;
            for(int it=0;it<3;it++)for(int j=0;j<6;j++)
                dispatch(perm[(order[j]+it)%6],false);
        }
'''+s[b:]
Path('factor.cpp').write_text(s)
