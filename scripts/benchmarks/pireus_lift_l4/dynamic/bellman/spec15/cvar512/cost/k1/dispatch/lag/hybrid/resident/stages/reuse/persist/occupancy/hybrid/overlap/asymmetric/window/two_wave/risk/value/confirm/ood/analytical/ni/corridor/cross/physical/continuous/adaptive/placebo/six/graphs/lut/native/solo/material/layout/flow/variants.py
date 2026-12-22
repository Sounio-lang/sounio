"""Frozen Flow16 factorial. No substitutions are applied to Flow250."""
from pathlib import Path
import hashlib

base=Path('base.ptx').read_text()
assert hashlib.sha256(base.encode()).hexdigest()=='3355c20d266cd5eae5c034051c4bc61ae683f7089ed4a7541c01db9f2ed8258a'

def splice(s,first,after,code=''):
    i=s.index(first)
    return s[:i]+code+s[s.index(after,i):]

def delayed(s):
    # These six words are immutable until the sample loop finishes.
    loads={}
    for field,offset in [('n0',16),('s0',24),('n1',48),('s1',56),('count',72),('ev',128)]:
        line=f'    ld.global.s64 %{field}, [%recordBase+{offset}];\n'
        assert s.count(line)==2
        loads[field]=line
        s=s.replace(line,'',1)
    slots=''.join(list(loads.values())[:4])
    s=s.replace('    scoreSlots:\n','    scoreSlots:\n'+slots)
    # A direct veto can enter fitProbe without going through scoreSlots.
    s=s.replace('    selectSlots:\n','    selectSlots:\n'+slots)
    s=s.replace('    mov.s64 %candX,%x;', ''.join(loads.values())+'    mov.s64 %candX,%x;')
    # Long-window tracing still has a valid definition in the generic form.
    s=s.replace('    mov.s64 %e16,%ema;', ''.join(loads.values())+'    mov.s64 %e16,%ema;')
    return s

def remat(s):
    # Rebuild the two final destinations at commit. w is incremented only
    # after addressing the output. Neither pointer is consumed earlier.
    dest='    mul.wide.u32 %offset,%i,136; add.u64 %state,%state,%offset;'
    out=s[s.index('    cvt.u32.u64 %block,%w;'):s.index('    add.u32 %tmp,%len,2;')]
    s=s.replace(dest,'').replace(out,'')
    s=s.replace('    commit:\n','    commit:\n    ld.param.u64 %state,[dst]; ld.param.u64 %out,[logbuf];\n'+dest+'\n'+out)
    s=s.replace('cvt.u64.u32 %N,%len; ','').replace('    mov.s64 %candX,%x;', '    cvt.u64.u32 %N,%len;\n    mov.s64 %candX,%x;')
    s=s.replace('shr.s64 %halfGate,%gate,1; ','').replace('    observe:\n','    observe:\n    shr.s64 %halfGate,%gate,1;\n')
    # Recreate the trace address after the risk loop instead of carrying it.
    trace=s[s.index('    mul.wide.u32 %trace,%i,384;'):s.index('    .reg .b64 %R,%A,')]
    return s.replace('    st.global.s64 [%trace+320],%sumTop;',trace+'    st.global.s64 [%trace+320],%sumTop;')

def prefix(s):
    # The host binds this cubin only for the 16-sample, config 5124 path.
    s=s.replace('ld.param.u32 %len,[steps];','mov.u32 %len,16;').replace('ld.param.u32 %cfg,[config];','mov.u32 %cfg,5124;')
    s=splice(s,'    setp.ne.u32 %p,%t,16; @%p bra step;', '    step: mov.s64')
    s=splice(s,'    setp.ge.u32 %p,%t,250;', '    add.s64 %delivered')
    s=splice(s,' setp.eq.u32 %p,%t,64;', '    setp.eq.u32 %p,%t,16;', '\n')
    s=s.replace('    setp.eq.and.u32 %q,%t,32,%adaptive; or.pred %p,%p,%q; ','    ')
    # t=16 is terminal. The full-state fit and rollback are still required.
    # The 250-step diagnostics below are undefined in the original prefix.
    for i in (152,168,176,184,192):
        s=''.join((l.split(',')[0]+', 0;\n') if f'st.global.s64 [%out+{i}],' in l else l for l in s.splitlines(True))
    return s

for mask in range(8):
    s=base
    for bit,fn in enumerate((delayed,remat,prefix)):
        if mask & (1<<bit): s=fn(s)
    Path(f'Flow{mask}.ptx').write_text(s)
