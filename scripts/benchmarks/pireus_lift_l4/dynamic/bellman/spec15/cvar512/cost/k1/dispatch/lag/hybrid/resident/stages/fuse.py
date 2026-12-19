"""Fuse the parent four-CTA sentinel into one CTA with four logical warps."""
from pathlib import Path
import re

def replace(src,old,new):
    assert src.count(old)==1,old
    return src.replace(old,new)

s=Path('Sentinel.ptx').read_text()
s=replace(s,'queuePtr) {','queuePtr, .param .u64 control) {')
s=replace(s,'mov.u32 %block, %ctaid.x;', '''.reg .b32 %logicalWarp,%logicalLane,%thread;
    mov.u32 %thread,%tid.x;
    shr.u32 %logicalWarp,%thread,5; and.b32 %logicalLane,%thread,31;
    mov.u32 %block,%logicalWarp;''')
s=replace(s,'mov.u32 %idx,%nctaid.x;', 'mov.u32 %idx,4;')
s=replace(s,'mov.u32 %i, %tid.x;', 'mov.u32 %i,%logicalLane;')
s=replace(s,'mov.u32 %slot,%ctaid.x;', 'mov.u32 %slot,%logicalWarp;')
s=replace(s,'setp.ge.u32 %p, %i, %nc; @%p ret;', 'setp.ge.u32 %p, %i, %nc; @%p bra done;')
route=Path('Route.ptx').read_text().split('.entry small(',1)[1].split('{',1)[1].split('}',1)[0]
route=route.replace('[ptr]','[control]').replace('[inputPtr]','[queuePtr]')
route=re.sub(r'%(?!tid\b)([A-Za-z]+)',r'%lookup_\1',route)
s=replace(s,'done:\n    ret;', '''done:
    bar.sync 0;
    setp.ne.u32 %p,%thread,0; @%p ret;
''' + route)
Path('Fused.ptx').write_text(s)
