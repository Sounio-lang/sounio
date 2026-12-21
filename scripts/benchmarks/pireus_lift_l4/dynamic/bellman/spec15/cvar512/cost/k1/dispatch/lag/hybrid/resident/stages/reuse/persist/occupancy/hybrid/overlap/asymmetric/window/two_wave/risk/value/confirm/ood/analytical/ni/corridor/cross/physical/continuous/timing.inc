        int force=-1;
        unsigned cut=1,audit=0;
        void *pubArgs[]={&snap,&scratch,&a.data,&steps,&n,&cfg,&smallCounts,&record,&force};
        void *bArgs[]={&state,&out,&a.data,&steps,&n,&cfg,&bqueue,&record,&cut,&audit,&snap};
        void *dArgs[]={&state,&out,&a.data,&steps,&n,&cfg,&queue,&record,&snap};
        auto kernel=[&](CUfunction f,int blocks,int threads,void **params){
            CHECK(cuLaunchKernel(f,blocks,1,1,threads,1,1,0,stream,params,nullptr));
        };
        auto dispatch=[&](int variant,bool verify){
            audit=verify;
            if(verify){
                CHECK(cuMemsetD32Async(out,0xdeadbeef,n*(32+stride)*2,stream));
                CHECK(cuMemsetD32Async(bqueue,0xdeadbeef,1025,stream));
                CHECK(cuMemsetD32Async(queue,0xdeadbeef,1025,stream));
            }
            CHECK(cuMemcpyDtoDAsync(state,snap,n*sizeof(S),stream));
            CHECK(cuEventRecord(ready,stream));
            CHECK(cuMemsetD32Async(record,0,12,stream));
            CHECK(cuMemsetD32Async(smallCounts,0,4,stream));
            CHECK(cuMemcpyDtoDAsync(record+8,decisions+(variant?12:0),12,stream));
            CHECK(cuEventRecord(forked,stream));
            CHECK(cuStreamWaitEvent(probe,forked,0));
            CHECK(cuLaunchKernel(publish,1,1,1,128,1,1,0,probe,pubArgs,nullptr));
            CHECK(cuEventRecord(published,probe));
            CHECK(cuMemsetD32Async(bqueue,0,1,stream));
            CHECK(cuMemsetD32Async(queue,0,1,stream));
            kernel(variant<2?wave[control]:gatedWave[variant-2][control],464,64,bArgs);
            if(verify)CHECK(cuMemcpyDtoDAsync(record+40,bqueue,4,stream));
            kernel(spec[control][1],n/32,32,dArgs);
            CHECK(cuStreamWaitEvent(stream,published,0));
            if(variant<2)kernel(resume[control],464,64,bArgs);
            kernel(spec[control][3],n/32,32,dArgs);
            kernel(spec[control][4],n/32,32,dArgs);
            CHECK(cuEventRecord(end,stream));CHECK(cuEventSynchronize(end));
            float ms; CHECK(cuEventElapsedTime(&ms,ready,end));
            if(!verify)return ms*1000.;
            unsigned rec[12],actual[4],cursor;
            CHECK(cuMemcpyDtoH(rec,record,sizeof rec));
            CHECK(cuMemcpyDtoH(actual,smallCounts,sizeof actual));
            CHECK(cuMemcpyDtoH(&cursor,bqueue,4));
            unsigned route=force<0?fields[0]:force;
            assert(rec[0]==route && rec[2]==0 && rec[3]==(variant?232:0));
            assert(rec[8]==route+1 && rec[9]==(route?1:2));
            assert(rec[7]==fields[7] && rec[5]==fields[5] && rec[6]==fields[6]);
            for(int k=0;k<4;k++)assert(actual[k]==expected[k]);
            if(variant==1)assert(rec[10]==232);
            else assert(rec[10]==cursor);
            if(!route)assert(cursor==1488);
            if(route){
                CHECK(cuMemcpyDtoH(slots.data(),queue,(eligible+1)*4));
                assert(slots[0]==eligible);
                vector<bool> seen(n);
                for(int k=1;k<=eligible;k++){
                    unsigned i=slots[k];
                    assert(i<n && !seen[i] && arms[0].gold[ids[i]].row[31]==1);
                    seen[i]=true;
                }
            }
            CHECK(cuMemcpyDtoH(result.data(),out,n*(32+stride)*8));
            CHECK(cuMemcpyDtoH(host.data(),state,n*sizeof(S)));
            int rollback=0;
            for(int i=0;i<n;i++){
                auto r=ids[i];
                auto &g=a.gold[r];
                I *row=result.data()+32*i,*tr=result.data()+n*32+stride*i;
                for(int k=0;k<17;k++)assert(host[i][k]==(steps==16?a.prefix[r][k]:g.row[k]));
                for(int k=steps==16?28:0;k<32;k++)assert(row[k]==g.row[k]);
                for(int k=steps==16?24:0;k<24+steps;k++)assert(tr[k]==g.tr[k]);
                for(int k:{274,275})assert(tr[steps==16?k-234:k]==g.tr[k]);
                rollback+=i<mixed.size() && row[31]<0;
            }
            if(control){
                int expectedRoll=0;
                for(int r:mixed)expectedRoll+=a.gold[r].row[31]<0;
                assert(rollback==expectedRoll && rollback>0);
                printf("rollback %zu %d %d %d\n",mixed.size(),variant,force,rollback);
            }else printf("audit %d %u %u %u\n",variant,route,rec[10],cursor);
            return ms*1000.;
        };
        if(control){
            for(force=-1;force<=1;force++)for(int v=0;v<4;v++)dispatch(v,true);
            return;
        }
        int perm[]={0,1,2,3};
        shuffle(perm,perm+4,orderSeed);
        double times[4][8];
        for(int it=-2;it<8;it++)for(int j=0;j<4;j++){
            int v=perm[(it+j+4)%4];
            double elapsed=dispatch(v,false);
            if(it>=0)times[v][it]=elapsed;
        }
        for(int v=0;v<4;v++)dispatch(v,true);
        printf("case %d %d %u %u %u\n",current,tick,fields[0],fields[5],fields[6]);
        for(auto &arm:times){
            printf("times");
            for(double elapsed:arm)printf(" %.3f",elapsed);
            puts("");
        }
        tick++;
