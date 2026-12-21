"""Change only tile scheduling. Keep the inherited sample-15 cancellation."""
from pathlib import Path

def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)

for length in (16,250):
    src=Path(f'RiskB{length}.ptx').read_text()
    start=src.index('mov.u32 %tmp,%ctaid.x;')
    src=src[:start]+src[src.index('ld.param.u64 %dispatch',start):]
    src=once(src,'setp.ne.u32 %p,%width,0; @%p ret; bar.sync 0; bra tileLoop;',
             'bar.sync 0; bra tileLoop;')
    # Only the leader polls. Publish stores 0 pending, 1 B, 2 D with GPU release.
    gate="""setp.ge.u32 %p,%tile,1024; @%p ret;
    setp.lt.u32 %p,%tile,%width; @%p bra admitted;
    @!%leader bra joinDecision;
    ld.param.u64 %offset,[control];
    WAIT
    setp.eq.u32 %p,%tmp,2;
    @%p st.shared.u32 [cursor],1024;
    joinDecision:
    bar.sync 0;
    ld.shared.u32 %tile,[cursor];
    bar.sync 0;
    setp.ge.u32 %p,%tile,1024; @%p ret;
    admitted:"""
    load='ld.acquire.gpu.global.u32 %tmp,[%offset+32];'
    wait="""mov.u32 %slot,%clock;
    poll:
    ld.acquire.gpu.global.u32 %tmp,[%offset+32];
    setp.ne.u32 %p,%tmp,0; @%p bra decided;
    nanosleep.u32 128;
    mov.u32 %mask,%clock; sub.u32 %mask,%mask,%slot;
    setp.lt.u32 %p,%mask,240000; @%p bra poll;
    decided:"""
    for name in ('Resident','Flow'):
        s=once(src,'setp.ge.u32 %p,%tile,1024; @%p ret;',
               gate.replace('WAIT',wait if name=='Resident' else load))
        if name=='Flow':
            s=once(s,'afterTrace:', '''afterTrace:
    setp.ne.u32 %p,%t,7; @%p bra lateCheck;
    setp.lt.u32 %p,%tile,%width; @%p bra lateCheck;
    ld.param.u64 %offset,[control];
    ld.acquire.gpu.global.u32 %tmp,[%offset+32];
    setp.eq.u32 %p,%tmp,2;
    bar.red.or.pred %p,0,%p;
    @%p ret;
    lateCheck:''')
        Path(f'{name}{length}.ptx').write_text(s)
