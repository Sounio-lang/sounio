"""Specialize the frozen K1 reduction and split eligible lanes on device."""
from pathlib import Path


def replace(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)


def span(src, begin, end, code):
    i = src.index(begin)
    return src[:i] + code + '\n    ' + src[src.index(end, i):]


def maximum(src):
    src = span(src, 'mov.s64 %rank1,', 'rotationLoop:', '')
    src = span(src, 'min.s64 %lo,%rank0', 'add.u32 %rotation',
               'max.s64 %rank0,%rank0,%D;')
    src = span(src, 'mov.s64 %sumTop,0;', 'st.global.s64 [%trace+2192]',
               'mov.s64 %sumTop,%rank0; sub.s64 %budget,%shadow,%paid;')
    return replace(src, '%rank<16>', '%rank<1>')


bound = 'setp.ge.u32 %p, %i, %nc; @%p ret;'
finish = '    ret;'


def queue(src, producer):
    src = replace(src, 'config)', 'config, .param .u64 queuePtr)')
    src = replace(src, bound, bound + """
    .reg .b64 %queue;
    .reg .b32 %slot;
    ld.param.u64 %queue,[queuePtr];""")
    if producer:
        # Exit before any state store. The consumer starts from the same snapshot.
        assert src.index('st.global.s64 [%state') > src.index('observe:')
        src = replace(src, 'mov.s64 %action,0;', '''mov.s64 %action,0;
    st.global.s64 [%trace+2192],0;
    st.global.s64 [%trace+2200],0;''')
        return replace(src, 'setp.lt.and.s64 %p,%paid,%shadow,%p; @%p bra observe;',
                       '''setp.lt.and.s64 %p,%paid,%shadow,%p; @!%p bra rejectLane;
    atom.global.add.u32 %slot,[%queue],1;
    mul.wide.u32 %offset,%slot,4;
    add.u64 %queue,%queue,%offset;
    st.global.u32 [%queue+4],%i;
    bra done;
rejectLane:''')
    return replace(src, 'ld.param.u64 %queue,[queuePtr];', '''ld.param.u64 %queue,[queuePtr];
    ld.global.u32 %slot,[%queue];
    setp.ge.u32 %p,%i,%slot; @%p bra done;
    mul.wide.u32 %offset,%i,4;
    add.u64 %queue,%queue,%offset;
    ld.global.u32 %i,[%queue+4];''')


def clock(src):
    # Record physical thread IDs before indirection, including empty tail blocks.
    src = replace(src, ') {\n    .reg .pred', ', .param .u64 timerPtr) {\n    .reg .pred')
    src = replace(src, bound, bound + '''
    .reg .b64 %begin,%end,%timer;
    mov.u64 %begin,%globaltimer;
    ld.param.u64 %timer,[timerPtr];
    mul.wide.u32 %offset,%i,16; add.u64 %timer,%timer,%offset;''')
    return replace(src, finish, '''    mov.u64 %end,%globaltimer;
    st.global.u64 [%timer],%begin;
    st.global.u64 [%timer+8],%end;
    ret;''')


rank = Path('StressGrid.ptx').read_text()
guard = Path('GuardGrid.ptx').read_text()
for name, code in [('Rank', rank), ('Max', maximum(rank)),
                   ('Select', queue(guard, True)), ('GatherRank', queue(rank, False)),
                   ('GatherMax', queue(maximum(rank), False))]:
    if 'bra done;' in code:
        code = replace(code, finish, 'done:\n' + finish)
    Path(name+'.ptx').write_text(code)
    Path(name+'Clock.ptx').write_text(clock(code))
