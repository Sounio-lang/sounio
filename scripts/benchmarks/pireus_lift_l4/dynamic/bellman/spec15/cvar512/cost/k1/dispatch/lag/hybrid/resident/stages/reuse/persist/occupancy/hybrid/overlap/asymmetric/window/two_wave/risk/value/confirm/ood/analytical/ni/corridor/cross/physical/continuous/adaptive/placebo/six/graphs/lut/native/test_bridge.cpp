// Link as libfixture.so in an isolated directory alongside gp2_l4.sio's ELF.
#include <cassert>
#include <cstdint>
#include <cstdio>
using Word=uintptr_t;
#include "bridge.hpp"
static int replays, launches;
static int reject(Word exec, Word stream){
    assert(exec==456 && stream==888);
    ++replays;
    return 701;
}
static int clear(Word,Word,Word,Word){return 0;}
static int mark(Word,Word){return 0;}
static int wait_for(Word,Word,Word){return 0;}
static int launch(Word f,Word grid,Word,Word,Word block,Word,Word,Word,Word stream,Word,Word){
    int i=launches++;
    assert(f==Word(25+i));
    assert(grid==Word(i==0?1:i==1?464:2048));
    assert(block==Word(i==0?128:i==1?64:32));
    assert(stream==Word(i==0?999:888));
    return 0;
}
extern "C" long fixture(GP2Entry entry){
    Word p[104]{Word(clear),Word(clear),Word(mark),Word(wait_for),Word(launch)};
    p[15]=888;
    p[16]=999;
    assert(invoke(entry,p,0)==300);
    p[24]=65536;
    for(int i=25;i<30;i++)p[i]=i;
    assert(invoke(entry,p,0)==0 && !p[34]);
    assert(invoke(entry,p,1)==0 && launches==5);
    p[34]=456;
    p[102]=Word(reject);
    for(int i=0;i<3;i++){
        assert(invoke(entry,p,1)==701);
        assert(replays==i+1 && launches==5);
    }
    fprintf(stderr,"PASS direct geometry and graph error without retry\n");
    return 0;
}
