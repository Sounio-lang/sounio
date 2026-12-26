"""Post-join D workers. Index before touching any per-chain storage."""
from pathlib import Path

cuts = (232,464,580,672,696)
grid = 2048
guard = """    ld.global.u32 %tmp,[%offset+36];
    setp.ne.u32 %p,%tmp,1; @%p ret;"""
index = '    mov.u32 %block, %ctaid.x; mov.u32 %i, %tid.x; mad.lo.u32 %i, %block, 32, %i;'
# The publisher event has completed. Route and prior are immutable
# for the remainder of this graph. B must never enter the D body.
active = """    ld.global.u32 %tmp,[%offset];
    setp.ne.u32 %p,%tmp,1; @%p ret;
    ld.global.u32 %tmp,[%offset+8];"""
for length in (16,250):
    src = Path(f'IndirectRetryD{length}.ptx').read_text()
    assert src.count(guard)==src.count(index)==1
    assert src.index(guard)<src.index(index)<src.index('    mul.wide.u32 %offset,%i,136;')
    assert 'ld.acquire' not in src
    for cut in cuts:
        assert 0 < cut < grid
        tail = src.replace(guard,active+'\n    setp.ne.u32 %p,%tmp,1; @%p ret;')
        tail = tail.replace(index,index+f'\n    add.u32 %i,%i,{cut*32};')
        Path(f'Tail{cut}_{length}.ptx').write_text(tail)
    # M reuses RetryD's full launch. B->D keeps every block. D->D
    # skips the prefix already handled by the speculative StartD.
    merged = src.replace(guard,active)
    merged = merged.replace(index,index+f'''
    setp.eq.u32 %p,%tmp,1;
    setp.lt.and.u32 %p,%block,672,%p;
    @%p ret;''')
    Path(f'Merged{length}.ptx').write_text(merged)
