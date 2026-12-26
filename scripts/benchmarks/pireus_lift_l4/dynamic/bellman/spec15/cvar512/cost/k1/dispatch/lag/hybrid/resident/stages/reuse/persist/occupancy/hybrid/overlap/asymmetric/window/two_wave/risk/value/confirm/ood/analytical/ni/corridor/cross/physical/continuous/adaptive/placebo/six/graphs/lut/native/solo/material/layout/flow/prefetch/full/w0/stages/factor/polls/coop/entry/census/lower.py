"""Generate poll ablations and an independent W32-A diagnostic."""
from pathlib import Path

# Tick marker 9 advances the sequence cursor after both streams join.
# Reserve 40960 bytes for the original marker rows before the census.
def arg(s):
    return s.replace('.param .u64 map) {','.param .u64 map, .param .u64 census) {')

row = """    .reg .u64 %rowPtr,%stamp;
    .reg .u32 %cursor;
    ld.param.u64 %rowPtr,[census];
    ld.global.u32 %cursor,[%rowPtr];
    mad.wide.u32 %rowPtr,%cursor,524304,%rowPtr;
    add.u64 %rowPtr,%rowPtr,40960;
"""
pub = Path('IndirectNativePublish.ptx').read_text()
release = '    st.release.gpu.global.u32 [%lookup_c+32],%lookup_i;'
assert pub.count(release)==1
Path('TimedPublish.ptx').write_text(arg(pub).replace(release,row+'''    .reg .u64 %after;
    mov.u64 %stamp,%globaltimer;
'''+release+'''
    mov.u64 %after,%globaltimer;
    st.global.u64 [%rowPtr],%stamp;
    st.global.u64 [%rowPtr+8],%after;'''))

for n in (16,250):
    a = Path(f'CoopW{n}.ptx').read_text()
    first = a.index('    ld.param.u64 %offset,[control];',a.index('.reg .pred %confirmedD;'))
    end = a.index('    ld.param.u64 %state',first)
    mid = a.index('    setp.eq.u32 %p,%t,3;',a.index('afterTrace:'))
    last = a.index('    setp.ne.u32 %p,%t,15;',mid)
    # Both retain the original final check for lanes still pending.
    Path(f'Initial{n}.ptx').write_text(a[:mid]+a[last:])
    Path(f'Repeat{n}.ptx').write_text(a[:first]+'    setp.ne.u32 %confirmedD,0,0;\n'+a[end:])
    if n!=16:
        continue
    # Each lane writes once. Low two bits give the acquired code, next
    # two the poll ordinal. A pending last read is censored at 16.
    def record(stage):
        return f'''    mov.u64 %stamp,%globaltimer;
    shl.b64 %stamp,%stamp,4;
    add.u32 %tag,%tmp,{stage};
    cvt.u64.u32 %encoded,%tag;
    or.b64 %stamp,%stamp,%encoded;
    st.global.u64 [%rowPtr+16],%stamp;
'''
    load = '    ld.acquire.gpu.global.u32 %tmp,[%offset+32];\n'
    assert a.count(load)==2
    out = a[:first]+row+'''    .reg .u32 %tag,%thread,%ordinal;
    .reg .u64 %encoded;
    .reg .pred %waiting;
    mov.u32 %thread,%ctaid.x;
    mov.u32 %tag,%tid.x;
    mad.lo.u32 %thread,%thread,32,%tag;
    mad.wide.u32 %rowPtr,%thread,8,%rowPtr;
'''+a[first:end]+a[end:mid]+a[mid:last].replace(load,load+'''    setp.eq.u32 %waiting,%tmp,0;
    @%waiting bra midPending;
    setp.eq.u32 %waiting,%t,3;
    selp.u32 %ordinal,4,8,%waiting;
'''+record('%ordinal')+'midPending:\n')+a[last:].replace(load,load+'''    setp.eq.u32 %waiting,%tmp,0;
    @%waiting bra censored;
'''+record('12')+'''    bra recorded;
censored:
    mov.u64 %encoded,12;
    st.global.u64 [%rowPtr+16],%encoded;
recorded:
''')
    shuffle = '    shfl.sync.idx.b32 %tmp,%tmp,0,31,0xffffffff;\n'
    out = out.replace(shuffle,shuffle+'''    setp.eq.u32 %waiting,%tmp,0;
    @%waiting bra entryPending;
'''+record('0')+'entryPending:\n')
    assert out.count('%globaltimer')==3
    Path('TimedW.ptx').write_text(arg(out))
