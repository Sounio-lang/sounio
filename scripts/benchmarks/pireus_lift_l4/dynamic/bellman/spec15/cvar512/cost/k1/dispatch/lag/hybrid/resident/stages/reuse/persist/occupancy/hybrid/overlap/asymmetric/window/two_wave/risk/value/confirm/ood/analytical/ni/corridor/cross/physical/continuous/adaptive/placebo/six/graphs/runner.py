"""Derive the crossed 24-arm benchmark from the frozen six-arm host."""
from pathlib import Path

s=Path('six.cpp').read_text()
def patch(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
def section(a,b,replacement):
    global s
    i=s.index(a)
    s=s[:i]+replacement+s[s.index(b,i):]

for old,new in [('panel==47527','panel==48111'),('96963597','38715963'),
                ('73480300','83569400'),('11978301','13128793')]:
    patch(old,new)
section('    CUstream normal,urgent;', '    CUevent forked,published;', '''
    constexpr int N=24;
    CUstream probes[6];
    LOAD(cuStreamCreateWithPriority);LOAD(cuCtxGetStreamPriorityRange);LOAD(cuStreamGetPriority);
    LOAD(cuStreamBeginCapture);LOAD(cuStreamEndCapture);
    LOAD(cuGraphGetNodes);LOAD(cuGraphNodeGetType);LOAD(cuGraphKernelNodeGetParams);
    LOAD(cuGraphKernelNodeSetAttribute);LOAD(cuGraphKernelNodeGetAttribute);
    LOAD(cuGraphInstantiate);LOAD(cuGraphDestroy);LOAD(cuGraphLaunch);LOAD(cuGraphExecDestroy);
    int least,highest;
    CHECK(cuCtxGetStreamPriorityRange(&least,&highest));
    assert(highest<=-5 && least>=0);
    for(int i=0;i<6;i++){
        int actual;
        CHECK(cuStreamCreateWithPriority(&probes[i],CU_STREAM_NON_BLOCKING,-i));
        CHECK(cuStreamGetPriority(probes[i],&actual));
        assert(actual==-i);
        printf("priority %d %d\\n",i,actual);
    }
    CUgraphExec execs[6][N]{};
''')
patch('    CHECK(cuStreamCreate(&normal,CU_STREAM_NON_BLOCKING));','')
section('    constexpr unsigned reserveBytes=', '    int current=-1;', '')
section('        double forecastUs=', '        unsigned cut=', '')
section('            CHECK(cuEventRecord(ready,stream));','            CHECK(cuMemsetD32Async(record,0,12,stream));','''            constexpr int variant=3;
            CUstream probe=probes[arm%6];
            bool early=(arm/6)%2;
            bool graph=arm>=12;
            auto enqueue=[&](){
''')
patch('CHECK(cuMemcpyDtoDAsync(record+8,decisions+(variant?12:0),12,stream));',
      'if(!early)CHECK(cuMemcpyDtoDAsync(record+8,decisions+12,12,stream));')
patch('            CHECK(cuEventRecord(published,probe));','''            CHECK(cuEventRecord(published,probe));
            // Publish reads only the previous route (+8), already reset to B.
            // Defer the width and score (+12, +16) without racing that read.
            if(early)CHECK(cuMemcpyDtoDAsync(record+12,decisions+16,8,stream));''')
patch('arm==5?reserveBytes:0','0')
patch('            CHECK(cuEventRecord(end,stream));CHECK(cuEventSynchronize(end));','''            };
            int mode=control?4+force:profile?2:verify?1:0;
            auto &exec=execs[mode][arm];
            if(graph && !exec){
                auto start=std::chrono::steady_clock::now();
                CUgraph plan;
                CHECK(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
                enqueue();
                CHECK(cuStreamEndCapture(stream,&plan));
                size_t count=0;
                CHECK(cuGraphGetNodes(plan,nullptr,&count));
                vector<CUgraphNode> nodes(count);
                CHECK(cuGraphGetNodes(plan,nodes.data(),&count));
                int kernels=0,found=0;
                for(auto node:nodes){
                    CUgraphNodeType type;
                    CHECK(cuGraphNodeGetType(node,&type));
                    if(type!=CU_GRAPH_NODE_TYPE_KERNEL)continue;
                    CUDA_KERNEL_NODE_PARAMS params{};
                    CHECK(cuGraphKernelNodeGetParams(node,&params));
                    bool isProbe=params.func==(profile?stampedProbe:publish);
                    found+=isProbe;
                    kernels++;
                    CUkernelNodeAttrValue attr{},readback{};
                    attr.priority=isProbe?-(arm%6):0;
                    CHECK(cuGraphKernelNodeSetAttribute(node,CU_KERNEL_NODE_ATTRIBUTE_PRIORITY,&attr));
                    CHECK(cuGraphKernelNodeGetAttribute(node,CU_KERNEL_NODE_ATTRIBUTE_PRIORITY,&readback));
                    assert(attr.priority==readback.priority);
                }
                assert(found==1 && kernels==5);
                CHECK(cuGraphInstantiate(&exec,plan,CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY));
                CHECK(cuGraphDestroy(plan));
                double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                printf("graph %d %d %d %zu %d %.3f\\n",mode,arm,-(arm%6),count,kernels,us);
            }
            CHECK(cuEventRecord(ready,stream));
            if(graph)CHECK(cuGraphLaunch(exec,stream));else enqueue();
            CHECK(cuEventRecord(end,stream));CHECK(cuEventSynchronize(end));''')
section('            if(arm==1){','            if(profile){','')
patch('for(int v=0;v<6;v++)dispatch(v,true);\n            return;', 'for(int v=0;v<N;v++)dispatch(v,true);\n            return;')
section('        int perm[]={','        printf("case ','''        int perm[N];
        iota(perm,perm+N,0);
        shuffle(perm,perm+N,orderSeed);
        double times[N][8];
        auto index=[&](int j,int it){
            int off=(j%2)?(j+1)/2:-j/2;
            return perm[(off+it+N)%N];
        };
        for(int it=-2;it<8;it++)for(int j=0;j<N;j++){
            int v=index(j,it);
            double elapsed=dispatch(v,false);
            if(it>=0)times[v][it]=elapsed;
        }
        for(int v=0;v<N;v++)dispatch(v,true);
        if(fields[0]){
            profile=true;
            for(int it=0;it<3;it++)for(int j=0;j<N;j++){
                int arm=index(j,it);
                dispatch(arm,false);
            }
        }
''')
patch('LOAD(cuGraphInstantiate);','LOAD(cuGraphUpload);LOAD(cuGraphInstantiate);')
patch('CHECK(cuGraphDestroy(plan));','CHECK(cuGraphDestroy(plan));\n                CHECK(cuGraphUpload(exec,stream));')
patch('    puts("PASS");','''    for(auto &group:execs)for(auto exec:group)if(exec)CHECK(cuGraphExecDestroy(exec));
    puts("PASS");''')
Path('graphs.cpp').write_text(s)
