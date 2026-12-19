"""Independent instrumented build. Store probe and CTA lifetimes outside route fields."""
from pathlib import Path

here=Path(__file__).resolve().parent
decl="""
.reg .b64 %tick,%where,%rel;
.reg .b32 %who;
.reg .pred %writer;
"""


def stamp(index,offset):
    return f"""
mov.u64 %tick,%globaltimer;
mov.u32 %who,%tid.x;
setp.eq.u32 %writer,%who,0;
ld.param.u64 %where,[control];
mov.u32 %who,{index};
mul.wide.u32 %rel,%who,16;
add.u64 %where,%where,%rel;
@%writer st.volatile.global.u64 [%where+{offset}],%tick;
"""


s=Path('../Publish.ptx').read_text()
s=s.replace('    mov.u32 %thread,%tid.x;',decl+stamp('0',40)+'    mov.u32 %thread,%tid.x;')
s=s.replace('    st.release.gpu.global.u32',stamp('0',48)+'    st.release.gpu.global.u32')
Path('Publish.ptx').write_text(s)
for arm,index in [('B','%tile'),('D','%ctaid.x')]:
    file=f'Start{arm}16.ptx'
    s=Path('../'+file).read_text()
    hook='    ld.param.u64 %state,[dst];'
    s=s.replace(hook,decl+stamp(index,64)+hook)
    s=s.replace('    ld.acquire.gpu.global.u32',stamp(index,72)+'    ld.acquire.gpu.global.u32')
    Path(file).write_text(s)

s=(here/'overlap.cpp').read_text()
s=s.replace('&record,40','&record,64+2048*16')
s=s.replace('it=control?passes-1:0','it=passes-1')
s=s.replace('            int trial=it-passes;', '''            if(u<5)continue;
            CHECK(cuMemsetD32Async(record,0,16+2048*4,stream));
            int trial=it-passes;''')
s=s.replace('            if(packed){', '''            vector<unsigned long long> stamps(8+4096);
            CHECK(cuMemcpyDtoH(stamps.data(),record,stamps.size()*8));
            using Tick=unsigned long long;
            Tick start=stamps[5],stop=stamps[6],cursor=start,covered=0;
            assert(start && stop>start);
            vector<pair<Tick,Tick>> spans;
            for(int w=0;w<2048;w++){
                Tick x=stamps[8+2*w],y=stamps[9+2*w];
                if(!x){assert(!y);continue;}
                assert(y>=x);
                spans.emplace_back(x,y);
            }
            assert(!spans.empty());
            sort(spans.begin(),spans.end());
            for(auto [x,y]:spans){
                Tick lo=max(x,cursor),hi=min(y,stop);
                if(hi>lo){covered+=hi-lo;cursor=hi;}
            }
            printf("trace %d %d %d %d %d %u %d %llu %llu %zu\\n",
                   gradual,dwell,phase,age,u,guess,packed,stop-start,covered,spans.size());
            if(packed){''')
s=s[:s.index('        if(control)return;')]+s[s.index('    };\n    auto check_full'):]
s=s.replace('    check_full();','').replace('2,4,8,16,32,64','2,4,8')
Path('clock.cpp').write_text(s)
