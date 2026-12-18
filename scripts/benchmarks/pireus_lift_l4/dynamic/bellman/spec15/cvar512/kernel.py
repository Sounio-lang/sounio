"""Add a prefix-only CVaR branch to the hash-verified speculative PTX."""
from pathlib import Path


def edit(s, old, new):
    assert s.count(old)==1, old
    return s.replace(old,new)


def update(a):
    # %E is observation minus forecast. Preserve the pre-update EMA threshold.
    return f"""
    abs.s64 %A,%E;
    mul.lo.s64 %L,%M{a},3; shr.s64 %L,%L,8;
    max.s64 %L,%L,4; min.s64 %L,%L,128;
    min.s64 %R,%A,%cap; shl.b64 %R,%R,8; add.s64 %R,%R,32;
    mad.lo.s64 %M{a},%M{a},63,%R; shr.s64 %M{a},%M{a},6;
    add.s64 %F{a},%F{a},%V{a};
    mad.lo.s64 %R,%V{a},4,%E; add.s64 %R,%R,4; shr.s64 %V{a},%R,3;
    add.s64 %R,%E,8; setp.le.s64 %p,%A,%L; @%p shr.s64 %V{a},%R,4;
    add.s64 %F{a},%F{a},%V{a};
"""


def step(a,k,j,op):
    return f"""
    mul.lo.s64 %R,%X,{k}; mad.lo.s64 %R,%Z,{j},%R;
    abs.s64 %A,%R; add.s64 %A,%A,8; shr.s64 %A,%A,4;
    setp.lt.s64 %p,%R,0; @%p neg.s64 %A,%A;
    sub.s64 %E,%Y,%A; sub.s64 %E,%E,%F{a};
    mul.lo.s64 %R,%E,%E; {op}.s64 %D,%D,%R;
""" + update(a)


s=Path('Guard.ptx').read_text()
s=edit(s,'    mov.s64 %action,0;', '''    .reg .b64 %R,%A,%L,%E,%X,%Z,%Y,%D,%K,%J,%FS,%VS,%MS,%FF,%VF,%MF;
    .reg .b64 %rank<16>,%hi,%lo,%sumTop,%budget,%ptr,%startPtr;
    .reg .b32 %meta,%horizon,%topK,%rotation,%h,%off32;
    st.global.s64 [%trace+2192],0;
    st.global.s64 [%trace+2200],0;
    mov.s64 %action,0;''')
branch = '''
    setp.ne.s64 %p,%flag,0; @%p bra undoStress;
    setp.ge.s64 %p,%paid,%shadow; @%p bra undoStress;
    // At this point src is the address of observation 17. Only read 1..16.
    sub.u64 %startPtr,%src,8192;
    sub.u64 %ptr,%startPtr,512; ld.global.u16 %meta,[%ptr];
    and.b32 %off32,%meta,127; cvt.u64.u32 %K,%off32; sub.s64 %K,%K,32;
    and.b32 %off32,%meta,128; setp.eq.u32 %p,%off32,0; selp.s64 %J,-16,0,%p;
    shr.u32 %topK,%meta,8; and.b32 %topK,%topK,31;
    setp.ge.u32 %p,%meta,8192; selp.u32 %horizon,16,8,%p;
    mov.u32 %rotation,0;
''' + ''.join(f'    mov.s64 %rank{i},-9223372036854775807;\n' for i in range(16)) + '''
rotationLoop:
    mov.s64 %X,%x; mov.s64 %Z,%z;
    mov.s64 %MS,%ema; mov.s64 %MF,%ema;
    mov.s64 %FS,%fast; mov.s64 %VS,%vel;
    sub.s64 %E,%y,%base; sub.s64 %E,%E,%fast;
''' + update('S') + '''
    sub.s64 %E,%y,%slowBase; sub.s64 %E,%E,%slowFast;
    abs.s64 %A,%E; min.s64 %R,%A,%cap; shl.b64 %R,%R,8;
    add.s64 %R,%R,32; mad.lo.s64 %MF,%MF,63,%R; shr.s64 %MF,%MF,6;
    mov.s64 %FF,0; mov.s64 %VF,0;
    mov.u32 %h,0; mov.s64 %D,0;
futureLoop:
    add.u32 %off32,%rotation,%h; and.b32 %off32,%off32,15;
    mul.wide.u32 %ptr,%off32,512; add.u64 %ptr,%ptr,%startPtr;
    ld.global.s16 %Y,[%ptr];
''' + step('S','%pk','%pj','add') + step('F','%K','%J','sub') + '''
    mov.s64 %Z,%X; mov.s64 %X,%Y;
    add.u32 %h,%h,1; setp.lt.u32 %p,%h,%horizon; @%p bra futureLoop;
'''
for i in range(16):
    branch+=f'    min.s64 %lo,%rank{i},%D; max.s64 %rank{i},%rank{i},%D; mov.s64 %D,%lo;\n'
branch+='''
    add.u32 %rotation,%rotation,1;
    setp.lt.u32 %p,%rotation,16; @%p bra rotationLoop;
    mov.s64 %sumTop,0;
'''
for i in range(16):
    branch+=f'    setp.gt.u32 %p,%topK,{i}; @%p add.s64 %sumTop,%sumTop,%rank{i};\n'
branch+='''
    sub.s64 %budget,%shadow,%paid; cvt.u64.u32 %R,%topK;
    mul.lo.s64 %budget,%budget,%R;
    st.global.s64 [%trace+2192],%sumTop;
    st.global.s64 [%trace+2200],%budget;
    setp.le.s64 %p,%sumTop,%budget; @%p bra observe;
undoStress:'''
s=edit(s,'    setp.eq.s64 %p,%flag,0; setp.lt.and.s64 %p,%paid,%shadow,%p; @%p bra observe;',branch)
Path('Stress.ptx').write_text(s)

host=Path('trace.sio').read_text()
host=edit(host,'while rep < 64 {','while rep < 10000 {')
host=edit(host,'let n = read_i64(h,0)','''let raw = read_i64(h,0)
        if raw == 0 { break }
        let n = if raw < 0 { 0 - raw } else { raw }
        let width = if raw < 0 { 276 } else { 274 }''')
host=edit(host,'(word % 280) < 274','(word % 280) < width')
Path('trace.sio').write_text(host)
