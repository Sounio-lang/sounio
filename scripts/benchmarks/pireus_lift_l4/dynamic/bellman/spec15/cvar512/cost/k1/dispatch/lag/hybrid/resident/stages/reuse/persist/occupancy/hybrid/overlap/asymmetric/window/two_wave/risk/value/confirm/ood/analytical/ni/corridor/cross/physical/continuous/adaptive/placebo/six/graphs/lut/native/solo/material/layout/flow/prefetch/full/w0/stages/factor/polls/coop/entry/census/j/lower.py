"""Apply I's warp-uniform entry protocol to its final poll."""
from pathlib import Path

for length in (16,250):
    src = Path(f'Initial{length}.ptx').read_text()
    begin = src.index('    mov.u32 %tmp,%laneid;')
    end = src.index('    setp.eq.u32 %p,%tmp,1;',begin)
    broadcast = src[begin:end]
    # Entry either exits the whole block, confirms D for every lane or
    # leaves every lane pending. No intermediate polls or per-lane exits
    # before the final check on the pinned full-warp launch.
    poll = '    ld.acquire.gpu.global.u32 %tmp,[%offset+32];\n'
    assert src.count(poll)==1 and src.index(poll)>end
    assert src.count('shfl.sync.idx.b32 %tmp,%tmp,0,31,0xffffffff;')==1
    assert src[end:src.index(poll)].count('ret;')==2
    assert '    @%confirmedD bra acceptD;\n    ld.param.u64 %offset,[control];\n'+poll in src
    Path(f'Final{length}.ptx').write_text(src.replace(poll,broadcast))
