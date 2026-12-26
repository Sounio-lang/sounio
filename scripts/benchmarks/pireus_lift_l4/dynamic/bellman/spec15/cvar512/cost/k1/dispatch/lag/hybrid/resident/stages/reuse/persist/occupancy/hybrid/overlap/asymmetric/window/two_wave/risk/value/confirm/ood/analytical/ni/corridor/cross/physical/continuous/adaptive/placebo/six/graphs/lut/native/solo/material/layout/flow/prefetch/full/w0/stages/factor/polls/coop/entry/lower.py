"""W32 entry variants, preserving every subsequent acquire."""
from pathlib import Path

for steps in (16, 250):
    a = Path(f'CoopW{steps}.ptx').read_text()
    load = '    @%p ld.acquire.gpu.global.u32 %tmp,[%offset+32];'
    assert a.count(load)==1
    # An unconfirmed hint never cancels or suppresses later polls.
    shuffle = '    shfl.sync.idx.b32 %tmp,%tmp,0,31,0xffffffff;'
    b = a.replace(load+'\n'+shuffle, '''    mov.u32 %tmp,0;
    @%p ld.relaxed.gpu.global.u32 %tmp,[%offset+32];
    shfl.sync.idx.b32 %tmp,%tmp,0,31,0xffffffff;
    setp.eq.u32 %q,%tmp,1;
    mov.u32 %tmp,0;
    @!%q bra.uni noHint;
''' + load + '\n' + shuffle + '\nnoHint:')
    assert b.count(shuffle)==2
    # Delay the shuffle until the address arithmetic is available.
    # The uniform guard remains before the full-mask shuffle. Move the
    # per-lane bounds exit after the shuffle and before dereferencing.
    start = a.index('    shfl.sync.idx')
    stop = a.index('    ld.param.u64 %state',start)
    end = a.index('    ld.global.u16 %tmp,[%laneId];',stop)
    bounds = '    setp.ge.u32 %p, %i, %nc; @%p ret;\n'
    assert a[stop:end].count(bounds)==1
    c = (a[:start]+a[stop:end].replace(bounds,'')+a[start:stop]
         +bounds+a[end:])
    for tag,src in [('B',b),('C',c)]:
        Path(f'Entry{tag}{steps}.ptx').write_text(src)
