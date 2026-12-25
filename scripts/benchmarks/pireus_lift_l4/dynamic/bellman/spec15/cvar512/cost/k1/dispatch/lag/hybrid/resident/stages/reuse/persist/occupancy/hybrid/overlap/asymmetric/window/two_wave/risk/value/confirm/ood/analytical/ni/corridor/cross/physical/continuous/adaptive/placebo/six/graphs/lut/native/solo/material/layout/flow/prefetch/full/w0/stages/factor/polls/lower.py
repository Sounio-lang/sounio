"""Specialize only StartD. Keep the entry B guard and sample 16 decision."""
from pathlib import Path

for length in (16,250):
    src=Path(f'Cancel{length}.ptx').read_text()
    start=src.index('    setp.eq.u32 %p,%t,3;')
    stop=src.index('afterEarly:\n',start)+len('afterEarly:\n')
    e=src[:start]+src[stop:]
    f=src[:start]+"""    setp.eq.u32 %p,%t,7;
"""+src[src.index('    @!%p bra afterEarly;',start):]
    # The publisher writes a single final release code per graph. Only
    # observing 2 (confirmed D) may suppress subsequent acquire loads.
    check="""    ld.param.u64 %offset,[control];
    ld.acquire.gpu.global.u32 %tmp,[%offset+32];
    setp.eq.u32 %p,%tmp,1;
    @%p ret;"""
    assert src.count(check)==3
    g=src.replace(check, '    .reg .pred %confirmedD;\n'+check+
                  '\n    setp.eq.u32 %confirmedD,%tmp,2;',1)
    g=g.replace('    @!%p bra afterEarly;','    @!%p bra afterEarly;\n    @%confirmedD bra afterEarly;')
    g=g.replace(check+'\nafterEarly:',check+'\n    setp.eq.u32 %confirmedD,%tmp,2;\nafterEarly:')
    g=g.replace(check+'\n\n    mov.s64 %prefix', '    @%confirmedD bra acceptD;\n'+check+'\nacceptD:\n    mov.s64 %prefix')
    assert g.count('@%confirmedD')==2 and g.count('setp.eq.u32 %confirmedD')==2
    for tag,out,n in [('E',e,2),('F',f,3),('G',g,3)]:
        assert out.count(check)==n
        Path(f'Poll{tag}{length}.ptx').write_text(out)
