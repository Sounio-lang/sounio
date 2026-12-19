"""Emit sm_89 guards and exact 65536-scaled nearest-neighbour routing."""
from pathlib import Path

for name in ['Max','Select','GatherMax','Max16','Select16','GatherMax16','Probe16']:
    text=Path(name+'.ptx').read_text()
    extra=', .param .u64 unused' if name in ('Max','Max16') else ''
    # Keep a uniform 8-parameter launch ABI, including the queue slot.
    assert text.count(') {\n    .reg .pred')==1
    text=text.replace(') {\n    .reg .pred',extra+', .param .u64 control) {\n    .reg .pred')
    flag=4 if name=='Probe16' else 0
    expected=int(not name.startswith('Max'))
    marker='    ld.param.u64 %state,'
    assert text.count(marker)==1
    text=text.replace(marker,f'''    ld.param.u64 %offset,[control];
    ld.global.u32 %tmp,[%offset+{flag}];
    setp.ne.u32 %p,%tmp,{expected}; @%p ret;
{marker}''')
    Path('Gate'+name+'.ptx').write_text(text)

points=[]
for row in Path('policy').read_text().splitlines():
    n,x,y,gain=map(float,row.split())
    if n!=65536: continue
    assert (x*n).is_integer() and (y*n).is_integer()
    points.append((int(x*n),int(y*n),int(gain>0),int(abs(gain)>20)))
assert len(points)==38

def router(stage):
    # control u32 words: path, escalate, prior, eligible, warps, votes, hits, small path.
    out=[f'''
.visible .entry {stage}(.param .u64 ptr, .param .u64 inputPtr) {{
    .reg .b64 %c,%in,%off,%dist,%best;
    .reg .b32 %e,%w,%i,%x,%y,%t,%j,%path,%change,%last,%lane;
    .reg .pred %p;
    ld.param.u64 %c,[ptr];
    ld.param.u64 %in,[inputPtr];
    mov.u32 %lane,%tid.x;
''']
    if stage=='feedback':
        out.append('''    ld.global.u32 %e,[%c+12];
    ld.global.u32 %w,[%c+16];
    shl.b32 %w,%w,5;
''')
    elif stage=='small':
        out.append('''    mov.u32 %e,0; mov.u32 %w,0;
''')
        for j in range(4):
            out.append(f'''    ld.global.u32 %x,[%in+{4*j}];
    add.u32 %e,%e,%x;
    setp.ne.u32 %p,%x,0; @%p add.u32 %w,%w,1;
''')
        out.append('''    st.global.u32 [%c+20],%e;
    st.global.u32 [%c+24],%w;
    shl.b32 %e,%e,9; shl.b32 %w,%w,14;
''')
    else:
        out.append('''    ld.global.u32 %t,[%c+4];
    setp.eq.u32 %p,%t,0; @%p ret;
    mul.wide.u32 %off,%lane,4; add.u64 %in,%in,%off;
    mov.u32 %e,0; mov.u32 %w,0;
''')
        for j in range(4):
            out.append(f'''    ld.global.u32 %x,[%in+{128*j}];
    add.u32 %e,%e,%x;
    setp.ne.u32 %p,%x,0; @%p add.u32 %w,%w,1;
''')
        for step in [16,8,4,2,1]:
            for r in ['e','w']:
                out.append(f'''    shfl.sync.down.b32 %t,%{r},{step},31,0xffffffff;
    add.u32 %{r},%{r},%t;
''')
        out.append('''    setp.ne.u32 %p,%lane,0; @%p ret;
    shl.b32 %e,%e,4; shl.b32 %w,%w,9;
''')
    out.append('    mov.u64 %best,0xffffffffffffffff;\n')
    for x,y,packed,change in points:
        out.append(f'''    sub.s32 %x,%e,{x}; sub.s32 %y,%w,{y};
    mul.wide.s32 %dist,%x,%x; mad.wide.s32 %dist,%y,%y,%dist;
    setp.lt.u64 %p,%dist,%best;
    @%p mov.u64 %best,%dist; @%p mov.u32 %path,{packed};
    @%p mov.u32 %change,{change};
''')
    if stage=='feedback':
        out.append('''    ld.global.u32 %last,[%c];
    setp.eq.u32 %p,%change,0; @%p mov.u32 %path,%last;
    st.global.u32 [%c+8],%path;
''')
    else:
        if stage=='small':
            out.append('''    ld.global.u32 %last,[%c+8];
    xor.b32 %t,%last,%path; st.global.u32 [%c+4],%t;
    st.global.u32 [%c+28],%path;
''')
        out.append('    st.global.u32 [%c],%path;\n')
    return ''.join(out)+'    ret;\n}\n'

Path('Route.ptx').write_text('.version 7.8\n.target sm_89\n.address_size 64\n'+
                            ''.join(map(router,['small','full','feedback'])))
