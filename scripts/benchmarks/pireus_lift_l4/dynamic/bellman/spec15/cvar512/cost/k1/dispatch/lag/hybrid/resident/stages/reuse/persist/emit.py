"""Keep each owner live across H16K1. Compact only the risk calculation."""
from pathlib import Path
import re

# The risk loop consumes these inputs. The result returns through slot zero.
inputs = 'src x z ema fast vel y base cap slowBase slowFast pk pj'.split()
decl = """
.shared .align 8 .b8 payload[26624];
.shared .align 4 .u32 cursor;
.reg .pred %eligible,%compact,%leader,%work,%acting;
.reg .b32 %tile,%lane,%mask,%live,%activeW,%saved,%threshold,%slot,%worker,%mine,%audit;
.reg .b64 %dispatch;
ld.param.u64 %dispatch,[unused];
ld.param.u32 %threshold,[cut];
ld.param.u32 %audit,[debug];
mov.u32 %lane,%tid.x; setp.eq.u32 %leader,%lane,0;
tileLoop:
@%leader atom.global.add.u32 %tile,[%dispatch],1;
@%leader st.shared.u32 [cursor],%tile;
bar.sync 0;
ld.shared.u32 %tile,[cursor];
bar.sync 0;
setp.ge.u32 %p,%tile,256; @%p ret;
@%leader st.shared.u32 [cursor],0;
"""
route = """
setp.eq.s64 %acting,%action,1;
sub.s64 %r,%y,%slowBase; sub.s64 %r,%r,%slowFast;
@%acting mul.lo.s64 %shadow,%r,%r;
setp.eq.and.s64 %eligible,%flag,0,%acting;
setp.lt.and.s64 %eligible,%paid,%shadow,%eligible;
vote.sync.ballot.b32 %mask,%eligible,0xffffffff;
and.b32 %tmp,%lane,31;
setp.eq.u32 %p,%tmp,0;
setp.ne.and.u32 %p,%mask,0,%p;
bar.red.popc.u32 %activeW,0,%p;
bar.red.popc.u32 %live,0,%eligible;
add.u32 %tmp,%live,31; shr.u32 %tmp,%tmp,5;
sub.u32 %saved,%activeW,%tmp;
setp.ge.u32 %compact,%saved,%threshold;
setp.ne.and.u32 %p,%audit,0,%leader;
mul.wide.u32 %offset,%tile,4; add.u64 %offset,%offset,%dispatch;
selp.u32 %tmp,65536,0,%compact;
mad.lo.u32 %tmp,%activeW,512,%tmp; add.u32 %tmp,%tmp,%live;
@%p st.global.u32 [%offset+4],%tmp;
@!%compact bra direct;
@%eligible atom.shared.add.u32 %slot,[cursor],1;
mov.u32 %tmp,payload; mad.lo.u32 %mine,%slot,8,%tmp;
mad.lo.u32 %worker,%lane,8,%tmp;
setp.lt.u32 %work,%lane,%live;
"""


def specialize(s):
    s = s.replace('control) {', 'control, .param .u32 cut, .param .u32 debug) {')
    s = s[:s.index('    ld.param.u64 %offset,[control]')] + decl + s[s.index('    ld.param.u64 %state,[dst]'):]
    s = s[:s.index('    mov.u32 %block, %ctaid.x;')] + """
mad.lo.u32 %i,%tile,256,%lane;
""" + s[s.index('    mul.wide.u32 %offset,%i,136;'):]
    s = s.replace('    sample:', 'mov.s64 %slowBase,0; mov.s64 %slowFast,0;\n    sample:')
    first = s.index('    setp.ne.s64 %p,%action,1;')
    loop = s[s.index('    sub.u64 %startPtr,%src,8192;'):s.index('    mov.s64 %sumTop,%rank0;')]
    code = route + '.reg .b64 '+','.join('%job_'+r for r in inputs)+';\n'
    for i,r in enumerate(inputs):
        code += f'@%eligible st.shared.b64 [%mine+{2048*i}],%{r};\n'
    code += 'bar.sync 0;\n'
    for i,r in enumerate(inputs):
        code += f'@%work ld.shared.b64 %job_{r},[%worker+{2048*i}];\n'
        loop = re.sub('%'+r+r'\b', '%job_'+r, loop)
    code += 'bar.sync 0; bra risk;\ndirect:\nmov.pred %work,%eligible;\n'
    code += ''.join(f'mov.b64 %job_{r},%{r};\n' for r in inputs)
    code += 'risk:\n@!%work bra finishRisk;\n' + loop + """
finishRisk:
@!%compact bra unpacked;
@%work st.shared.b64 [%worker],%rank0;
bar.sync 0;
@%eligible ld.shared.b64 %rank0,[%mine];
unpacked:
@!%acting bra observe;
@!%eligible bra undoStress;
"""
    s = s[:first] + code + s[s.index('    mov.s64 %sumTop,%rank0;'):]
    return s.replace('    ret;', '    bar.sync 0; bra tileLoop;')


for suffix in ('', '16'):
    src = Path('GateMax'+suffix+'.ptx').read_text()
    Path('Persist'+suffix+'.ptx').write_text(specialize(src))
