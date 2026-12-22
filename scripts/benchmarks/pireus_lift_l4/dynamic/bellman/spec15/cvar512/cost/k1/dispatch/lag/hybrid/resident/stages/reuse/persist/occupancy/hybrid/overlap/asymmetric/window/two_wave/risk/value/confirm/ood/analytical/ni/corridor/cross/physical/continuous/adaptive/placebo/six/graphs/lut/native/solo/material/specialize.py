"""Specialize the frozen sm_89 producers. Keep independent destinations for state."""
from pathlib import Path
import re

def lower(src, fused, name):
    probe=name=='NativePublish'
    compact=name.startswith('FinishD')
    # Flow, StartD and RetryD are serialized on the same stream. The
    # concurrent probe only reads the bank. FinishD follows the full D pass.
    if name.startswith('StartD'):
        src=src.replace(') {',', .param .u64 initial) {',1)
    src=src.replace(') {',', .param .u64 bank, .param .u64 map) {',1)
    src=src.replace('    shr.u32 %tmp,%i,8;',"""
    .reg .b64 %recordBase,%laneId;
    ld.param.u64 %laneId,[map];
    mul.wide.u32 %offset,%i,2;
    add.u64 %laneId,%laneId,%offset;
    ld.global.u16 %tmp,[%laneId];
    ld.param.u64 %recordBase,[bank];
    mul.wide.u32 %offset,%tmp,3272;
    add.u64 %recordBase,%recordBase,%offset;
    shr.u32 %tmp,%i,8;""",1)
    src,n=re.subn(r'(ld.global.s64 %\w+, \[)%(?:state|original)(\+\d+\];)',r'\1%recordBase\2',src)
    assert n in (17,34), (name,n)
    # Insert after the final address computation, before any sample reads.
    loc=src.index('    and.b32 %mode,%cfg,7;')
    if fused and not probe:
        # Reuse the original 256-lane sample layout for risk processing.
        code='' if compact else """
    .reg .b64 %from,%to;
    .reg .b32 %left,%val;
    add.u64 %from,%recordBase,136;
    mov.u64 %to,%src;
    add.u32 %left,%len,2;
stage_samples:
    ld.global.u16 %val,[%from];
    st.global.u16 [%to],%val;
    add.u64 %from,%from,2;
    add.u64 %to,%to,512;
    sub.u32 %left,%left,1;
    setp.ne.u32 %p,%left,0;
    @%p bra stage_samples;
"""
    else:
        code='    add.u64 %src,%recordBase,136;\n'
        for x,y in [('%src+512','%src+2'),('%src,%src,1024','%src,%src,4'),
                    ('%src,%src,512','%src,%src,2'),('%startPtr,%src,8192','%startPtr,%src,32'),
                    ('%startPtr,%job_src,8192','%startPtr,%job_src,32'),
                    ('%ptr,%startPtr,512','%ptr,%startPtr,2'),('%ptr,%off32,512','%ptr,%off32,2')]:
            src=src.replace(x,y)
    return src[:loc]+code+src[loc:]

for file in [Path('NativePublish.ptx')]+[Path(f'{op}{n}.ptx') for op in ('Flow','StartD','RetryD','FinishD') for n in (16,250)]:
    for mode in ('Fused','Indirect'):
        Path(mode+file.name).write_text(lower(file.read_text(),mode=='Fused',file.stem))
