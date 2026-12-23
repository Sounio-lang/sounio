"""Extend 49840 CPU reference to all batches and emit the frozen Value-5 score."""
from pathlib import Path
from hashlib import sha256
import re

def pinned(name, digest):
    data=Path(name).read_bytes()
    assert sha256(data).hexdigest()==digest
    return data.decode()

s=pinned("oracle.cpp","fe0629416146215e168c306dd5867c23965c5d40b0378b8f9b1c2b74e01f5f93")
pinned("schedule.txt","b9a2bdaca21388c3f503aa300045157b1c1893fe50146c668013f8002039b501")
score=pinned("score.hpp","07da1587824790633e965d452a54bcb8588b42c79add6b116b9e3793199674eb")
s=s[:s.index('        if(!control){\n            auto &prior')] + s[s.index('        for(int r:ids){\n            uint16_t'):]
s=s.replace('71435612','187451470').replace('94186200','218514700').replace('14926107','381514700')
s=s.replace('count==1937','count==22018').replace('        rng.seed(', '        assert(!dense.empty() && !cold.empty());\n        rng.seed(')
s=s.replace('        if(!control)printf("selected', '''        uint64_t ref[6]{};
        if(!control)copy_n(tape[tick+1][5].begin(),6,ref);
        meta.write((char*)ref,sizeof ref);
        if(!control)printf("selected''')
s=s.replace('    save();check_full();\n    for(int r:mixed)', '    assert(base+mixed.size()<65536);\n    save();check_full();\n    for(int r:mixed)')
Path('full.cpp').write_text(s)
margin=re.search(r'margin\[\]=\{(.*?)\}',score)[1]
assert len(margin.split(','))==645
# Width for policy 5 is nonzero exactly when margin <=342 and votes >32.
# The age 64/65 branch changes score only. Validate all six fields per batch.
Path('policy.ptx').write_text('''.version 7.8
.target sm_89
.address_size 64
.const .align 4 .s32 margins[645] = {'''+margin+'''};
.visible .entry advance(.param .u64 record, .param .u64 history) {
    .reg .b64 r,h,addr;
    .reg .b32 route,last,votes,hits,age,idx,m,width,score;
    .reg .pred same,d,small,high,tall;
    ld.param.u64 r,[record];
    ld.param.u64 h,[history];
    ld.global.u32 route,[r];
    ld.global.u32 votes,[r+20];
    ld.global.u32 hits,[r+24];
    ld.global.u32 last,[h];
    ld.global.u32 age,[h+20];
    add.u32 age,age,1;
    setp.eq.u32 same,last,route;
    @!same mov.u32 age,1;
    mov.u32 width,0;
    mov.u32 score,0;
    setp.ne.u32 d,route,0;
    @d bra store;
    mad.lo.u32 idx,hits,129,votes;
    mov.u64 addr,margins;
    mad.wide.u32 addr,idx,4,addr;
    ld.const.s32 m,[addr];
    setp.le.s32 small,m,342;
    setp.gt.and.u32 high,votes,32,small;
    @high mov.u32 width,232;
    @high mov.u32 score,28531;
    sub.u32 idx,age,64;
    setp.lt.and.u32 tall,idx,2,!small;
    @tall mov.u32 score,4650;
store:
    st.global.u32 [h],route;
    st.global.u32 [h+4],width;
    st.global.u32 [h+8],score;
    st.global.u32 [h+12],votes;
    st.global.u32 [h+16],hits;
    st.global.u32 [h+20],age;
    ret;
}
''')
