"""Share only the first acquire, before any per-chain exits."""
from pathlib import Path

load = '    ld.acquire.gpu.global.u32 %tmp,[%offset+32];'
warp = """    mov.u32 %tmp,%laneid;
    setp.eq.u32 %p,%tmp,0;
    @%p ld.acquire.gpu.global.u32 %tmp,[%offset+32];
    shfl.sync.idx.b32 %tmp,%tmp,0,31,0xffffffff;"""
block = """    .shared .align 4 .b32 routeWord;
    mov.u32 %tmp,%tid.x;
    setp.eq.u32 %p,%tmp,0;
    @%p ld.acquire.gpu.global.u32 %tmp,[%offset+32];
    @%p st.shared.u32 [routeWord],%tmp;
    bar.sync 0;
    ld.shared.u32 %tmp,[routeWord];"""

for n in (16,250):
    src = Path(f'PollG{n}.ptx').read_text()
    stride = 'mad.lo.u32 %i, %block, 32, %i;'
    assert src.count(load)==3 and src.count(stride)==1
    assert src.index(load)<src.index(stride)
    for arm,threads,code in [('W',32,warp),('X',64,warp),('T',64,block)]:
        out = src.replace(load,code,1).replace(stride,stride.replace(' 32,',f' {threads},'))
        Path(f'Coop{arm}{n}.ptx').write_text(out)
