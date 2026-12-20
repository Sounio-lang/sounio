"""Bound outstanding speculative work independently of the persistent queue."""
from pathlib import Path

claim = """
.reg .b32 %ticket,%poll;
@!%leader bra ticketDone;
ld.param.u64 %offset,[control];
ld.acquire.gpu.global.u32 %tmp,[%offset+32];
setp.ne.u32 %p,%tmp,0;
@%p bra resolved;
atom.global.add.u32 %ticket,[%offset+44],1;
setp.lt.u32 %p,%ticket,WINDOW;
@%p bra takeTile;
mov.u32 %poll,128;
waitProbe:
nanosleep.u32 128;
ld.acquire.gpu.global.u32 %tmp,[%offset+32];
setp.ne.u32 %p,%tmp,0;
@%p bra resolved;
sub.u32 %poll,%poll,1;
setp.ne.u32 %p,%poll,0;
@%p bra waitProbe;
atom.global.add.u32 %ticket,[%offset+40],1;
bra retire;
resolved:
setp.eq.u32 %p,%tmp,1;
@%p bra takeTile;
retire:
mov.u32 %tile,1024;
bra ticketDone;
takeTile:
atom.global.add.u32 %tile,[%dispatch],1;
ticketDone:
"""
for n in (16,250):
    source=Path(f'StartB{n}.ptx').read_text()
    old='@%leader atom.global.add.u32 %tile,[%dispatch],1;'
    assert source.count(old)==1
    for window in (32,58,116,232):
        Path(f'W{window}_{n}.ptx').write_text(source.replace(old,claim.replace('WINDOW',str(window))))
    # After the join, resume only on a confirmed B with a miss or timeout.
    source=Path(f'RetryB{n}.ptx').read_text()
    old='ld.global.u32 %tmp,[%offset+36];'
    assert source.count(old)==1
    Path(f'Rescue{n}.ptx').write_text(source.replace(old,"""
ld.global.u32 %tmp,[%offset];
setp.ne.u32 %p,%tmp,0; @%p ret;
ld.global.u32 %tmp,[%offset+40];
setp.eq.u32 %p,%tmp,0;
@%p ld.global.u32 %tmp,[%offset+36];
@!%p mov.u32 %tmp,0;
"""))
