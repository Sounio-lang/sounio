"""Add per-warp entry and exit timestamps in a separate diagnostic build."""
from pathlib import Path


def instrument(src, stage):
    # Recompute the address on exit to avoid keeping timer registers live.
    decl = """
    .reg .b64 %timesPtr,%tick,%warpOff;
    .reg .b32 %localThread,%globalThread,%blockId,%width;
    .reg .pred %writeTime;
"""
    def stamp(end):
        offset = 32768*stage+8*end
        return f"""
    mov.u64 %tick,%globaltimer;
    ld.param.u64 %timesPtr,[times];
    mov.u32 %localThread,%tid.x;
    mov.u32 %blockId,%ctaid.x;
    mov.u32 %width,%ntid.x;
    mad.lo.u32 %globalThread,%width,%blockId,%localThread;
    and.b32 %localThread,%localThread,31;
    setp.eq.u32 %writeTime,%localThread,0;
    shr.u32 %globalThread,%globalThread,5;
    mul.wide.u32 %warpOff,%globalThread,16;
    add.u64 %timesPtr,%timesPtr,%warpOff;
    @%writeTime st.volatile.global.u64 [%timesPtr+{offset}],%tick;
"""
    header,body = src.split(') {',1)
    body = body.replace('ret;', 'bra stopClock;')
    return (header+', .param .u64 times) {' + decl + stamp(0) +
            body[:body.rindex('}')]+'\nstopClock:\n'+stamp(1)+'ret;\n}\n')


for index,name in enumerate(['Fused','GateMax16','GateSelect16','GateGatherMax16']):
    Path(name+'.ptx').write_text(instrument(Path('../../'+name+'.ptx').read_text(),index))
for n in (64,128,256):
    name=f'T{n}_16.ptx'
    Path(name).write_text(instrument(Path('../'+name).read_text(),0))

# Keep the measured executable unchanged and replay only the audit pass.
here = Path(__file__).resolve().parent
s = (here/'sweep.cpp').read_text()
s = s.replace('    CUevent ready,end;', '''    CUdeviceptr stamps;
    CHECK(cuMemAlloc(&stamps,4*2048*16));
    CUevent ready,end;''')
s = s.replace('&record};','&record,&stamps};').replace('&audit};','&audit,&stamps};')
s = s.replace('it=control?passes-1:0','it=passes-1')
s = s.replace('            if(verify){','''            CHECK(cuMemsetD32Async(stamps,0,4*2048*4,stream));
            if(verify){''')
s = s.replace('            if(!verify)continue;', '#include "clocks.inc"')
s = s[:s.index('        if(control)return;')] + s[s.index('    };\n    auto check_full'):]
s = s.replace('    check_full();','').replace('2,4,8,16,32,64','2,4,8')
Path('clocks.cpp').write_text(s)
