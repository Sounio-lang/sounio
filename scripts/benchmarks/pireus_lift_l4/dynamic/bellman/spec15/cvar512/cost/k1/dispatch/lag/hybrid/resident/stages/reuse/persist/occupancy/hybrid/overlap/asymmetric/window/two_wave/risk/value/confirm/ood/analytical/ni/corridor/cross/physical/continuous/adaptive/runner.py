"""Add the causal predictor to the frozen 47145 host. Reuse worker cubins."""
from pathlib import Path
s='#include "tree.hpp"\n'+Path('continuous.cpp').read_text()
def patch(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
patch('panel==44277 || panel==44507','panel==47145')
patch('panel==44277?1129387:1247651','67215613')
patch('(panel==44277?31265102:33245100)','53427300')
patch('(panel==44277?4129912:4431920)','8491730')
patch('    int current=-1;', '''    static_assert(sizeof(Frame)==144);
    CUfunction predictor=load("Adaptive");
    CUevent available,selected;
    CHECK(cuEventCreate(&available,0));CHECK(cuEventCreate(&selected,0));
    CUdeviceptr answer;
    CHECK(cuMemAlloc(&answer,4));
    int current=-1;''')
patch('        if(recording){','''        if(recording){
            printf("trace %d %zu %u %u %u %u %u %d\\n",current,tape.size()-1,
                   fields[0],fields[5],fields[6],tape.back()[5][1],tape.back()[2][1],span>0 && age<=0);''')
patch('        int force=-1;', '''        int force=-1;
        int lag=control?1:tick;
        assert(lag>=1);
        if(control){
            Frame dummy[2]{};
            dummy[1][5]={0,232,0,90,4,1};
            CHECK(cuMemcpyHtoD(actions,dummy,sizeof dummy));
        }
        CUdeviceptr previous=actions+sizeof(Frame)*lag+5*24;
        void *predictArgs[]={&previous,&answer};
        int x[5]={90,4,1,90,4};
        if(!control){
            auto &a=tape[tick][5], &b=tape[tick-1][5];
            x[0]=a[3];x[1]=a[4];x[2]=a[5];
            x[3]=int(a[3])-int(b[3]);x[4]=int(a[4])-int(b[4]);
        }
        unsigned gold=forecast(x);
        double forecastUs=0,deviceUs=0;''')
patch('auto dispatch=[&](int variant,bool verify){','auto dispatch=[&](int arm,bool verify){')
patch('            CHECK(cuEventRecord(ready,stream));','''            CHECK(cuEventRecord(ready,stream));
            int variant=arm==2?3:arm;
            if(arm==3){
                kernel(predictor,1,1,predictArgs);
                CHECK(cuEventRecord(available,stream));
                CHECK(cuEventSynchronize(available));
                unsigned ppm=0;
                CHECK(cuMemcpyDtoH(&ppm,answer,4));
                variant=ppm>217200?1:3;
                CHECK(cuEventRecord(selected,stream));
                if(verify)assert(ppm==gold);
            }''')
patch('            if(!verify)return ms*1000.;','''            if(arm==3){
                float a,b;
                CHECK(cuEventElapsedTime(&a,ready,available));
                CHECK(cuEventElapsedTime(&b,ready,selected));
                deviceUs=a*1000.;forecastUs=b*1000.;
            }
            if(!verify)return ms*1000.;''')
patch('mixed.size(),variant,force,rollback','mixed.size(),arm,force,rollback')
patch('variant,route,rec[10],cursor','arm,route,rec[10],cursor')
patch('double times[4][8];','double times[6][8];')
patch('if(it>=0)times[v][it]=elapsed;', '''if(it>=0){
                times[v][it]=elapsed;
                if(v==3){times[4][it]=deviceUs;times[5][it]=forecastUs;}
            }''')
patch('printf("case %d %d %u %u %u\\n",current,tick,fields[0],fields[5],fields[6]);',
      'printf("case %d %d %u %u %u %u\\n",current,tick,fields[0],fields[5],fields[6],gold);')
Path('adaptive.cpp').write_text(s)
