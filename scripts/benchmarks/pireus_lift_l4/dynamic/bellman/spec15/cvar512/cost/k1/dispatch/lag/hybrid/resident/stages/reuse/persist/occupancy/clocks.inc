            // Sum warp durations and stage spans independently of clean timings.
            vector<unsigned long long> ticks(4*2048*2);
            CHECK(cuMemcpyDtoH(ticks.data(),stamps,ticks.size()*8));
            printf("clock %d %d %d %d %d %d",gradual,dwell,phase,age,u,packed);
            for(int f=0;f<(reg?1:4);f++){
                int warps=reg?grid[u][0]*threads/32:(f?2048:4);
                assert(warps<=2048);
                unsigned long long first=~0ULL,last=0,sum=0;
                for(int w=0;w<warps;w++){
                    int pos=2*(f*2048+w);
                    auto start=ticks[pos],stop=ticks[pos+1];
                    assert(start && stop>=start);
                    first=min(first,start);
                    last=max(last,stop);
                    sum+=stop-start;
                }
                assert(last>first && sum);
                printf(" %llu %llu",sum,last-first);
            }
            puts("");
