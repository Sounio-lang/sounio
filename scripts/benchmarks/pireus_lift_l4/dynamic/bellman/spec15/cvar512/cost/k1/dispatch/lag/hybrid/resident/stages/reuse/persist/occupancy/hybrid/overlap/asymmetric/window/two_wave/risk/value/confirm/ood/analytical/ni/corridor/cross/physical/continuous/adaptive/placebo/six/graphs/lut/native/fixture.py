"""Bind the frozen six-slot paired fixture to a Madaros native dispatcher."""
from pathlib import Path
from hashlib import sha256
p=Path('lut.cpp')
assert sha256(p.read_bytes()).hexdigest()=='0e7e22e8ea2795ea1ea1a80ea878007d59cd989bf13d0db394401267c301bb0e'
s=p.read_text()
s=s[:s.index('int main(')]+'''using Word=uintptr_t;
#include "bridge.hpp"
static_assert(sizeof(Word)==8 && sizeof(CUkernelNodeAttrValue)<=64 &&
              sizeof(CUDA_KERNEL_NODE_PARAMS)<=128);
extern "C" long fixture(long(*native)(Word*,long)){
    int panel=48722,block=-1;
    ifstream("block")>>block;
    bool prepared[6][6]{};
'''+s[s.index('    assert((panel'):]
s=s.replace('arm==2?"Lut":arm==3?"Warp":"Both"', 'arm==3?"Warp":"Native"')
s=s.replace('            if(graph && !exec){','''            bool port=arm==2 || arm==4;
            Word p[104];
            if(port){
                Word args[]={
                    Word(cuMemsetD32Async),Word(cuMemcpyDtoDAsync),Word(cuEventRecord),
                    Word(cuStreamWaitEvent),Word(cuLaunchKernel),
                    arm==4?0:Word(cuStreamBeginCapture),Word(cuStreamEndCapture),
                    Word(cuGraphGetNodes),Word(cuGraphNodeGetType),Word(cuGraphKernelNodeGetParams),
                    Word(cuGraphKernelNodeSetAttribute),Word(cuGraphKernelNodeGetAttribute),
                    Word(cuGraphInstantiate),Word(cuGraphDestroy),0,
                    Word(stream),Word(probe),Word(forked),Word(published),record,smallCounts,
                    decisions,bqueue,queue,Word(n),Word(variants[arm][profile]),
                    Word(profile?stampedFlow:gatedWave[1][control]),Word(spec[control][1]),
                    Word(spec[control][3]),Word(spec[control][4]),Word(pubArgs),Word(bArgs),
                    Word(dArgs),audit,Word(exec)};
                static_assert(sizeof(args)==35*sizeof(Word));
                memcpy(p,args,sizeof args);
                p[102]=Word(cuGraphLaunch);
                p[103]=Word(cuGraphUpload);
                if(!prepared[mode][arm]){
                    memset(p+35,0,67*sizeof(Word));
                    auto start=std::chrono::steady_clock::now();
                    long status=invoke(native,p,0);
                    if(status){fprintf(stderr,"prepare %ld\\n",status);abort();}
                    exec=CUgraphExec(p[34]);
                    assert(bool(exec)==(arm==2));
                    double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                    if(exec)printf("graph %d %d %d %zu 5 %.3f\\n",mode,arm,-priority,p[36],us);
                    else printf("direct %d %d\\n",mode,arm);
                    prepared[mode][arm]=true;
                }
            }
            if(!port && graph && !exec){''')
s=s.replace('if(graph)CHECK(cuGraphLaunch(exec,stream));else enqueue();','''if(port){
                long status=invoke(native,p,1);
                if(status){fprintf(stderr,"issue %ld\\n",status);abort();}
            }else if(graph)CHECK(cuGraphLaunch(exec,stream));else enqueue();''')
s=s.replace('puts("PASS");','puts("PASS"); return 0;')
Path('fixture.cpp').write_text(s)
