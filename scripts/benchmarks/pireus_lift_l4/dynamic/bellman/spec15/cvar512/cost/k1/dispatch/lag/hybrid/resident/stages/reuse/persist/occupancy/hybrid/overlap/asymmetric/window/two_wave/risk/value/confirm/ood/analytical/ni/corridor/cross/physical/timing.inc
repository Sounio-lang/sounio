        if(!control){
            const auto extra=aux[current][tick];
            int force=-1;
            unsigned cut=1,audit=0;
            void *pubArgs[]={&snap,&scratch,&a.data,&steps,&n,&cfg,&smallCounts,&record,&force};
            void *bArgs[]={&state,&out,&a.data,&steps,&n,&cfg,&bqueue,&record,&cut,&audit,&snap};
            void *dArgs[]={&state,&out,&a.data,&steps,&n,&cfg,&queue,&record,&snap};
            auto kernel=[&](CUfunction f,int blocks,int threads,void **params){
                CHECK(cuLaunchKernel(f,blocks,1,1,threads,1,1,0,stream,params,nullptr));
            };
            auto dispatch=[&](unsigned width,bool profile,bool verify){
                assert(width==0 || width==232);
                if(verify){
                    CHECK(cuMemsetD32Async(out,0xdeadbeef,n*(32+stride)*2,stream));
                    CHECK(cuMemsetD32Async(bqueue,0xdeadbeef,1025,stream));
                }
                CHECK(cuMemcpyDtoDAsync(state,snap,n*sizeof(S),stream));
                CHECK(cuEventRecord(ready,stream));
                CHECK(cuMemsetD32Async(record,0,12,stream));
                CHECK(cuMemsetD32Async(smallCounts,0,4,stream));
                CHECK(cuMemcpyDtoDAsync(record+8,decisions+(width?12:0),12,stream));
                if(profile)CHECK(cuEventRecord(mark[0],stream));
                CHECK(cuEventRecord(forked,stream));
                CHECK(cuStreamWaitEvent(probe,forked,0));
                CHECK(cuLaunchKernel(publish,1,1,1,128,1,1,0,probe,pubArgs,nullptr));
                if(profile)CHECK(cuEventRecord(mark[5],probe));
                CHECK(cuEventRecord(published,probe));
                CHECK(cuMemsetD32Async(bqueue,0,1,stream));
                CHECK(cuMemsetD32Async(queue,0,1,stream));
                kernel(wave[0],464,64,bArgs);
                if(profile)CHECK(cuEventRecord(mark[1],stream));
                if(verify)CHECK(cuMemcpyDtoDAsync(record+40,bqueue,4,stream));
                kernel(spec[0][1],n/32,32,dArgs);
                CHECK(cuStreamWaitEvent(stream,published,0));
                if(profile)CHECK(cuEventRecord(mark[2],stream));
                kernel(resume[0],464,64,bArgs);
                if(profile)CHECK(cuEventRecord(mark[3],stream));
                kernel(spec[0][3],n/32,32,dArgs);
                if(profile)CHECK(cuEventRecord(mark[4],stream));
                kernel(spec[0][4],n/32,32,dArgs);
                CHECK(cuEventRecord(end,stream));CHECK(cuEventSynchronize(end));
                if(verify){
                    unsigned rec[12],actual[4],cursor;
                    CHECK(cuMemcpyDtoH(rec,record,sizeof rec));
                    CHECK(cuMemcpyDtoH(actual,smallCounts,sizeof actual));
                    CHECK(cuMemcpyDtoH(&cursor,bqueue,4));
                    assert(!rec[0] && !rec[2] && rec[3]==width && cursor==1488);
                    assert(rec[10]==(width?232:1488));
                    for(int k=0;k<4;k++)assert(actual[k]==expected[k]);
                    CHECK(cuMemcpyDtoH(result.data(),out,n*(32+stride)*8));
                    CHECK(cuMemcpyDtoH(host.data(),state,n*sizeof(S)));
                    for(int i=0;i<n;i++){
                        auto r=ids[i];
                        auto &g=a.gold[r];
                        I *row=result.data()+32*i,*tr=result.data()+n*32+stride*i;
                        for(int k=0;k<17;k++)assert(host[i][k]==a.prefix[r][k]);
                        for(int k=28;k<32;k++)assert(row[k]==g.row[k]);
                        for(int k=24;k<40;k++)assert(tr[k]==g.tr[k]);
                        for(int k:{274,275})assert(tr[k-234]==g.tr[k]);
                    }
                }
                return us(ready,end);
            };
            const int order8[]={0,1,7,2,6,3,5,4};
            for(int position=0;position<8;position++){
                int cell=(order8[position]+extra.index)%8;
                int count=cell&4?10:4,repeat=cell&2?10:8;
                int background=cell&1?extra.real:extra.shuffled;
                mt19937 randomOrder(772301u+panel+31*extra.index);
                int perm[10];iota(perm,perm+count,0);
                shuffle(perm,perm+count,randomOrder);
                vector<double> times[2];
                long long start=now();
                for(int it=-2;it<repeat;it++)for(int j=0;j<count;j++){
                    int u=perm[(j+it+count)%count];
                    double val=dispatch(u==0?232:u==1?0:background,false,false);
                    if(it>=0 && u<2)times[u].push_back(val);
                }
                long long stop=now();
                // Instrument separate rotations in the same background.
                double stages[2][8]{};
                for(int it=0;it<2;it++)for(int j=0;j<count;j++){
                    int u=perm[(j+it*(count/2))%count];
                    double total=dispatch(u==0?232:u==1?0:background,u<2,false);
                    if(u>=2)continue;
                    CUevent points[]={ready,mark[0],mark[1],mark[2],mark[3],mark[4],end};
                    for(int k=0;k<6;k++)stages[u][k]+=us(points[k],points[k+1])/2;
                    stages[u][6]+=us(mark[0],mark[5])/2;
                    stages[u][7]+=total/2;
                }
                printf("cell %d %d %d %d %d %d %d %lld %lld",current,tick,position,cell,background,
                       fields[5],fields[6],start,stop);
                for(int u:{0,1}){
                    assert(times[u].size()==repeat);
                    for(double time:times[u])printf(" %.3f",time);
                    for(double stage:stages[u])printf(" %.3f",stage);
                }
                puts("");
            }
            audit=1;
            dispatch(232,false,true);dispatch(0,false,true);
            printf("exact %d %d\n",current,tick);
            tick++;
            return;
        }
