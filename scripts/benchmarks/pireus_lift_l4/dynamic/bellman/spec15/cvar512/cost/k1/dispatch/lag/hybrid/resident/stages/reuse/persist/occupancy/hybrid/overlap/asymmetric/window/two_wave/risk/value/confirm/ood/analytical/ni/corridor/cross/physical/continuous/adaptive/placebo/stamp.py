"""Instrument diagnostic cubins only. All timestamps are GPU globaltimer ns."""
from pathlib import Path

def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

s=Path('Publish.ptx').read_text()
s=once(s,'    mov.u32 %thread,%tid.x;', '''
    .reg .b64 %clockProbe,%baseProbe;
    .reg .pred %firstProbe;
    mov.u32 %thread,%tid.x;
    setp.eq.u32 %firstProbe,%thread,0;
    ld.param.u64 %baseProbe,[control];
    mov.u64 %clockProbe,%globaltimer;
    @%firstProbe st.global.u64 [%baseProbe+48],%clockProbe;''')
key='st.release.gpu.global.u32 [%lookup_c+32],%lookup_i;'
s=once(s,key,'''mov.u64 %clockProbe,%globaltimer;
    st.global.u64 [%baseProbe+56],%clockProbe;
    '''+key+'''
    mov.u64 %clockProbe,%globaltimer;
    st.global.u64 [%baseProbe+64],%clockProbe;''')
Path('ProbeTime.ptx').write_text(s)
for name in ('Flow16','RiskB16'):
    s=Path(name+'.ptx').read_text()
    s=once(s,'tileLoop:', '''
    .reg .b64 %tc,%ta,%tb;
    .reg .b32 %ci;
    .reg .pred %writeStamp;
    mov.u32 %ci,%ctaid.x;
    mul.wide.u32 %ta,%ci,8;
    ld.param.u64 %tb,[control];
    add.u64 %ta,%ta,%tb;
    mov.u64 %tc,%globaltimer;
    .reg .pred %firstTicket;
    mov.pred %firstTicket,%leader;
    tileLoop:''')
    s=once(s,'ld.shared.u32 %tile,[cursor];\nbar.sync 0;', """ld.shared.u32 %tile,[cursor];
    @%firstTicket st.global.u64 [%ta+72],%tc;
    mov.pred %firstTicket,0;
    bar.sync 0;""")
    def cancel(stage):
        return f'''and.pred %writeStamp,%p,%leader;
    mov.u64 %tc,%globaltimer;
    @%writeStamp st.global.u64 [%ta+{72+3712*stage}],%tc;
    @%p ret;'''
    if name=='Flow16':
        key='@%p ret;\n    admitted:'
        s=once(s,key,cancel(1)+'\n    admitted:')
        s=once(s,'@%p ret;\n    lateCheck:',cancel(2)+'\n    lateCheck:')
    s=once(s,'@%p ret;\n\n    mov.s64 %prefix',cancel(3)+'\n\n    mov.s64 %prefix')
    Path(name+'Time.ptx').write_text(s)
