"""Specialize W0 workers without changing the queue, output or control ABI."""
from pathlib import Path


def cancel(s):
    # Only the published B code can cancel StartD. A pending choice must
    # continue. The existing sample-16 check remains the final guard.
    entry = '    setp.ne.u32 %p,%tmp,1; @%p ret;'
    checkpoint = '    afterTrace:\n'
    assert s.count(entry)==s.count(checkpoint)==1
    poll = """
    ld.param.u64 %offset,[control];
    ld.acquire.gpu.global.u32 %tmp,[%offset+32];
    setp.eq.u32 %p,%tmp,1;
    @%p ret;
"""
    s = s.replace(entry,entry+poll)
    return s.replace(checkpoint,checkpoint+"""
    setp.eq.u32 %p,%t,3;
    setp.eq.or.u32 %p,%t,7,%p;
    @!%p bra afterEarly;
"""+poll+'afterEarly:\n')


def persistent(s):
    # The leader claims the tile and checks cancellation before publishing
    # its number. All 64 lanes exit together. Retain sample 8 and 16 checks.
    i = s.index('@%leader st.shared.u32 [cursor],%tile;')
    j = s.index('@%leader st.shared.u32 [cursor],0;',i)
    s = s[:i]+"""    @!%leader bra tileReady;
    setp.ge.u32 %p,%tile,1024; @%p bra publishTile;
    setp.lt.u32 %p,%tile,%width; @%p bra publishTile;
    ld.param.u64 %offset,[control];
    ld.acquire.gpu.global.u32 %tmp,[%offset+32];
    setp.eq.u32 %p,%tmp,2;
    @%p mov.u32 %tile,1024;
publishTile:
    st.shared.u32 [cursor],%tile;
tileReady:
    bar.sync 0;
    ld.shared.u32 %tile,[cursor];
    bar.sync 0;
    setp.ge.u32 %p,%tile,1024; @%p ret;
"""+s[j:]
    return s


for steps,base in [(16,'Flow0'),(250,'IndirectFlow250')]:
    Path(f'Cancel{steps}.ptx').write_text(cancel(Path(f'IndirectStartD{steps}.ptx').read_text()))
    Path(f'Fast{steps}.ptx').write_text(persistent(Path(base+'.ptx').read_text()))
