"""Patch the frozen job 47527 host. No worker or probe instructions change."""
from pathlib import Path
s=Path('factor.cpp').read_text()
def patch(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)

for old,new in [('panel==47330','panel==47527'),('73422197','96963597'),
                ('63157100','73480300'),('10257211','11978301')]:
    patch(old,new)
patch('    CUstream probe;', '''    CUstream normal,urgent;
    LOAD(cuStreamCreateWithPriority);LOAD(cuCtxGetStreamPriorityRange);LOAD(cuStreamGetPriority);
    int least,highest,realPriority;
    CHECK(cuCtxGetStreamPriorityRange(&least,&highest));
    CHECK(cuStreamCreateWithPriority(&urgent,CU_STREAM_NON_BLOCKING,highest));
    CHECK(cuStreamGetPriority(urgent,&realPriority));
    assert(realPriority==highest && highest<0);
    printf("priority %d %d %d\\n",least,highest,realPriority);''')
patch('cuStreamCreate(&probe,','cuStreamCreate(&normal,')
patch('    int current=-1;', '''    constexpr unsigned reserveBytes=12288;
    for(auto f:{gatedWave[1][0],gatedWave[1][1],stampedFlow}){
        int base,limited;
        CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&base,f,64,0));
        CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&limited,f,64,reserveBytes));
        printf("capacity %d %d %u\\n",base,limited,reserveBytes);
        assert(base==8 && limited==5);
    }
    int current=-1;''')
patch('        const int prerecorded=gold>217200?1:3;', '')
patch('            int variant=arm<2?3:arm<4?1:prerecorded;', '''            constexpr int variant=3;
            CUstream probe=arm==4?urgent:normal;
            if(arm==2 || arm==3){
                CHECK(cuEventRecord(available,stream));
                if(arm==3)CHECK(cuEventSynchronize(available));
            }''')
assert s.count('if(arm%2)')==2
s=s.replace('if(arm%2)','if(arm==1)')
patch('                if(arm==5)variant=ppm>217200?1:3;','')
patch('''            kernel(profile?(variant==1?stampedB:stampedFlow):
                   (variant==1?wave[control]:gatedWave[1][control]),464,64,bArgs);''',
'''            CHECK(cuLaunchKernel(profile?stampedFlow:gatedWave[1][control],
                464,1,1,64,1,1,arm==5?reserveBytes:0,stream,bArgs,nullptr));''')
patch('double times[9][12]','double times[7][12]')
patch('if(v%2)times[6+v/2][it]=forecastUs;', 'if(v==1)times[6][it]=forecastUs;')
Path('six.cpp').write_text(s)
