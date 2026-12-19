"""Specialize frozen GPU4 PTX for 65536 lanes, configuration 5124."""
from pathlib import Path

words = """xx xz zz xy zy yy up down trip fresh sse p0 p1 choice reject
x z vel fast ema pk pj tau stopAge e32 slowBase slowFast slowVel action base""".split()
assert len(words) == 30
hook = '    mov.s64 %prefix,%sse;'


def source(name):
    s = Path(name+'.ptx').read_text()
    assert s.count(hook) == 1
    if name == 'Sentinel':
        s = s.replace('queuePtr)', 'queuePtr, .param .u64 control)')
    return s.replace('control) {', 'control, .param .u64 snapshot) {')


def transfer(full, save):
    index = 'i' if full else ('thread' if save else 'idx')
    size = 65536 if full else 128
    lines = ['.reg .b64 %cp;', 'ld.param.u64 %cp,[snapshot];',
             f'mul.wide.u32 %offset,%{index},8;', 'add.u64 %cp,%cp,%offset;']
    for j, name in enumerate(words):
        loc = f'[%cp+{j*size*8}]'
        lines.append(f'st.global.s64 {loc},%{name};' if save else
                     f'ld.global.s64 %{name},{loc};')
    return '\n'.join(lines)+'\n'


def locate():
    # Invert the fused probe mapping after the packed queue remap.
    s = 'shr.u32 %tmp,%i,5; mov.u32 %idx,4;\n'
    for b in range(4):
        w = b*512 + (((b*2654435761) & 0xffffffff) >> 16) % 512
        s += f'setp.eq.u32 %p,%tmp,{w}; @%p mov.u32 %idx,{b};\n'
    return s + """setp.eq.u32 %p,%idx,4; @%p bra sample;
and.b32 %tmp,%i,31; mad.lo.u32 %idx,%idx,32,%tmp;
"""


def prefix(full):
    s = source('Sentinel' if full else 'Fused')
    s = s.replace('    sample:', '''mov.s64 %slowBase,0; mov.s64 %slowFast,0;
mov.s64 %slowVel,0;
    sample:''')
    s = s.replace(hook, transfer(full, True)+hook)
    if not full:
        return s
    s = s[:s.index('    mov.u32 %idx,%nctaid.x;')] + s[s.index('mov.u32 %i, %tid.x;'):]
    return s[:s.index(hook)] + """
sub.s64 %r,%y,%base; sub.s64 %r,%r,%fast;
mul.lo.s64 %paid,%r,%r;
sub.s64 %r,%y,%slowBase; sub.s64 %r,%r,%slowFast;
mul.lo.s64 %shadow,%r,%r;
setp.eq.s64 %p,%action,1; setp.eq.and.s64 %p,%flag,0,%p;
setp.lt.and.s64 %p,%paid,%shadow,%p;
vote.sync.ballot.b32 %idx,%p,0xffffffff;
mov.u32 %tmp,%tid.x; setp.ne.u32 %p,%tmp,0; @%p bra done;
popc.b32 %tmp,%idx; atom.global.add.u32 %slot,[%queue],%tmp;
setp.ne.u32 %p,%idx,0; @%p atom.global.add.u32 %slot,[%queue+4],1;
bra done;
""" + s[s.index('    observe:'):]


for full, tag in enumerate(('Sample', 'Common')):
    for suffix in ('16', ''):
        s = prefix(full)
        if not suffix:
            s = s.replace('%i,384;', '%i,2240;').replace('trace+320]', 'trace+2192]').replace('trace+328]', 'trace+2200]')
        Path('New'+tag+suffix+'.ptx').write_text(s)
        for op in ('Max', 'Select', 'GatherMax'):
            s = source('Gate'+op+suffix)
            resume = ('' if full else locate()) + transfer(full, False) + """
mov.s64 %y,%x; mov.u32 %t,15; add.u64 %src,%src,8192;
setp.ne.s64 %vetoed,%stopAge,0; bra resumed;
"""
            s = s.replace('    sample:', resume+'    sample:').replace(hook, 'resumed:\n'+hook)
            Path('New'+tag+op+suffix+'.ptx').write_text(s)

s = Path('Route.ptx').read_text().split('.visible .entry full')[0]
s = s.replace('inputPtr)', 'inputPtr, .param .u32 forcePath)')
s = s[:s.index('    mov.u32 %e,0;')] + """
ld.global.u32 %e,[%in]; ld.global.u32 %w,[%in+4];
st.global.u32 [%c+20],%e; st.global.u32 [%c+24],%w;
shl.b32 %w,%w,5;
""" + s[s.index('    mov.u64 %best,'):]
s = s.replace('    st.global.u32 [%c],%path;', """
ld.param.u32 %t,[forcePath]; setp.lt.u32 %p,%t,2;
@%p mov.u32 %path,%t;
st.global.u32 [%c],%path;""")
Path('NewLookup.ptx').write_text(s)
