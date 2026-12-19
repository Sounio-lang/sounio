"""Diagnostic-only builds for the internal probe and decision clock spans."""
from pathlib import Path

def once(src,old,new):
    assert src.count(old)==1,old
    return src.replace(old,new)

for name in ('Sentinel','Fused','Route'):
    s=Path(name+'.ptx').read_text()
    if name=='Route':
        s=s.split('.visible .entry full')[0]
        s=once(s,'inputPtr) {','inputPtr, .param .u64 clocks) {')
        s=once(s,'    ld.param.u64 %c,[ptr];','''    .reg .b64 %ts0,%ts1,%cl;
    mov.u64 %ts0,%globaltimer;
    ld.param.u64 %cl,[clocks];
    ld.param.u64 %c,[ptr];''')
        s=once(s,'    ret;', '''    mov.u64 %ts1,%globaltimer;
    st.global.u64 [%cl+2048],%ts0;
    st.global.u64 [%cl+2056],%ts1;
    ret;''')
    else:
        param='queuePtr' if name=='Sentinel' else 'control'
        s=once(s,param+') {',param+', .param .u64 clocks) {')
        s=once(s,'    ld.param.u64 %state,','''    .reg .b64 %ts0,%ts1,%cl,%ofs;
    .reg .b32 %id;
    mov.u64 %ts0,%globaltimer;
    ld.param.u64 %cl,[clocks];
    ld.param.u64 %state,''')
        index='mov.u32 %id,%tid.x;'
        if name=='Sentinel':
            index+=' mov.u32 %tmp,%ctaid.x; mad.lo.u32 %id,%tmp,32,%id;'
        s=once(s,'done:',f'''done:
    mov.u64 %ts1,%globaltimer;
    {index}
    mul.wide.u32 %ofs,%id,16; add.u64 %ofs,%cl,%ofs;
    st.global.u64 [%ofs],%ts0;
    st.global.u64 [%ofs+8],%ts1;''')
        if name=='Fused':
            s=once(s,'    ld.param.u64 %lookup_c,','''    mov.u64 %ts0,%globaltimer;
    ld.param.u64 %lookup_c,''')
            s=once(s,'    ret;', '''    mov.u64 %ts1,%globaltimer;
    st.global.u64 [%cl+2048],%ts0;
    st.global.u64 [%cl+2056],%ts1;
    ret;''')
    Path('Clock'+name+'.ptx').write_text(s)
