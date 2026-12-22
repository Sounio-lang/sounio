"""Apply bounded software prefetches to the frozen RP worker."""
from pathlib import Path
import hashlib

rp = Path('RP.ptx').read_text()
if hashlib.sha256(rp.encode()).hexdigest() != '7d9de7df9db3ef4dcfdc6c04ecf1ed9c65e436563120f8b49b4629d64f3848a7':
    raise ValueError('unexpected RP')

def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(old)
    return s.replace(old, new)

def samples(s, ahead, pair):
    if not (ahead or pair):
        return s
    init = '.reg .pred %more;\n'
    if pair:
        # Records have 3272-byte stride and the first sample is at +140.
        init += '    .reg .b32 %packed,%low; .reg .pred %even;\n'
        if ahead:
            init += '    ld.global.u32 %packed,[%src];\n'
        body = '''and.b32 %low,%t,1; setp.eq.u32 %even,%low,0;
'''
        if not ahead:
            body += '    @%even ld.global.u32 %packed,[%src];\n'
        body += '''    cvt.s64.s16 %y,%packed;
    shr.u32 %packed,%packed,16;
'''
        if ahead:
            body += '''    setp.lt.and.u32 %more,%t,15,!%even;
    @%more ld.global.u32 %packed,[%src+2];
'''
    else:
        init += '    .reg .b64 %nextY; ld.global.s16 %nextY,[%src];\n'
        body = '''mov.s64 %y,%nextY;
    setp.lt.u32 %more,%t,15; @%more ld.global.s16 %nextY,[%src+2];
'''
    s = replace(s, '    sample:', '    '+init+'    sample:')
    return replace(s, 'ld.global.s16 %y,[%src];', body)

def future(s):
    # Only advance along the same circular history available to this lane.
    s = replace(s, '    rotationLoop:', '''    .reg .b64 %predY; .reg .pred %hasNext;
    rotationLoop:
    mul.wide.u32 %ptr,%rotation,2; add.u64 %ptr,%ptr,%startPtr;
    ld.global.s16 %predY,[%ptr];''')
    s = replace(s, '    add.u32 %off32,%rotation,%h;', '''    mov.s64 %Y,%predY;
    add.u32 %off32,%h,1; setp.lt.u32 %hasNext,%off32,%horizon;
    add.u32 %off32,%rotation,%off32;''')
    return replace(s, 'ld.global.s16 %Y,[%ptr];', '@%hasNext ld.global.s16 %predY,[%ptr];')

for mask in range(8):
    code = samples(rp, mask & 1, mask & 2)
    if mask & 4:
        code = future(code)
    Path(f'Flow{mask}.ptx').write_text(code)
