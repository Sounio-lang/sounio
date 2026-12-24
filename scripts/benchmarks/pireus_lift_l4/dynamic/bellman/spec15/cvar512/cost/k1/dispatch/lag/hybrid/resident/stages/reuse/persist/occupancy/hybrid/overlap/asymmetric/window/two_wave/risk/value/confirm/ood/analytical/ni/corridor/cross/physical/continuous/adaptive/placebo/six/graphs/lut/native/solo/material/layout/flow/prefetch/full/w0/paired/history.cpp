// Extend the frozen CPU warp counts with six shadow policy words per batch.
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include "score.hpp"
int main() {
    std::array<unsigned,6> prev{};
    int active=0;
    for(int i=0;i<22018;i++){
        uint64_t g[7];
        assert(fread(g,sizeof g,1,stdin)==1);
        if(i<2)continue;
        if(!g[1])prev={};
        unsigned votes=0,hits=0,route=g[2];
        for(int j=3;j<7;j++){votes+=g[j];hits+=g[j]!=0;}
        std::array<unsigned,6> next{route,0,0,votes,hits,route==prev[0]?prev[5]+1:1};
        if(!route)next[2]=score(votes,hits,prev[5]?int(votes)-int(prev[3]):0,
                            next[5],prev[5]?int(hits)-int(prev[4]):0,5,next[1]);
        active+=next[1]!=0;
        assert(fwrite(next.data(),24,1,stdout)==1);
        prev=next;
    }
    assert(getchar()==EOF && active>0);
    fprintf(stderr,"shadow_active %d\n",active);
}
