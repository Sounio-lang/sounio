"""Apply a four-cell probe factorial and two direct references to the GP2 host."""
from pathlib import Path
s=Path('graphs.cpp').read_text()
def patch(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)

for old,new in [('panel==48111','panel==48722'),('38715963','71435612'),
                ('83569400','94186200'),('13128793','14926107'),('int N=24','int N=6')]:
    patch(old,new)
patch('    CUfunction fused=load', '''
    // Compare all ordered warp counts against the host's original nearest point.
    LOAD(cuMemFree);
    {
        constexpr unsigned total=33*33*33*33;
        vector<unsigned> values(5*total);
        CUdeviceptr buffer;
        CHECK(cuMemAlloc(&buffer,values.size()*4));
        CHECK(cuMemsetD32Async(buffer,0xffffffff,values.size(),nullptr));
        void *args[]={&buffer};
        CHECK(cuLaunchKernel(load("Exhaustive"),total,1,1,128,1,1,0,nullptr,args,nullptr));
        CHECK(cuMemcpyDtoH(values.data(),buffer,values.size()*4));
        CHECK(cuMemFree(buffer));
        int visited[5][129]{},unique=0;
        for(unsigned i=0;i<total;i++){
            unsigned t=i,v=0,h=0;
            for(int j=0;j<4;j++){
                unsigned c=t%33;
                t/=33;
                assert(values[5*i+j]==c);
                v+=c; h+=c>0;
            }
            if(!visited[h][v]){
                unsigned counts[]={v,h};
                visited[h][v]=1+next_path(65536,counts,false,0,128);
                unique++;
            }
            unsigned route=visited[h][v]-1;
            assert(values[5*i+4]==(v+(h<<8)+(route<<16)+(route<<17)));
        }
        assert(unique==315);
        printf("equivalence %u %d PASS\\n",total,unique);
    }
    CUfunction fused=load''')
patch('    inspect(stampedProbe,"ProbeTime",128);','''    inspect(stampedProbe,"ProbeTime",128);
    inspect(publish,"Publish",128);
    CUfunction variants[N][2]{};
    for(int arm=0;arm<N;arm++){
        if(arm<2 || arm==5){
            variants[arm][0]=publish;
            variants[arm][1]=stampedProbe;
        }else{
            string name=arm==2?"Lut":arm==3?"Warp":"Both";
            for(int diag=0;diag<2;diag++){
                string module=name+(diag?"ProbeTime":"Publish");
                variants[arm][diag]=load(module);
                inspect(variants[arm][diag],module,128);
            }
        }
    }''')
patch('''            CUstream probe=probes[arm%6];
            bool early=(arm/6)%2;
            bool graph=arm>=12;''','''            bool graph=arm>0 && arm<5;
            int priority=graph?2:arm;
            CUstream probe=probes[priority];
            bool early=graph;''')
assert s.count('profile?stampedProbe:publish')==2
s=s.replace('profile?stampedProbe:publish','variants[arm][profile]').replace('-(arm%6)','-priority')
patch('double times[N][8]','double times[N][12]')
patch('it<8;it++','it<12;it++')
Path('lut.cpp').write_text(s)
