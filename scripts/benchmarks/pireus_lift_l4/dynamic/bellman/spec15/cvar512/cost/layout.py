"""Preserve the frozen 256-lane kernel. Address independent tiles in the larger launch."""
from pathlib import Path

for name in ('Guard','Stress'):
    src=Path(name+'.ptx').read_text()
    assert src.count('    ld.global.s64 %k0, [%state+0];')>=1
    src=src.replace('    ld.global.s64 %k0, [%state+0];','''    shr.u32 %tmp,%i,8;
    mul.wide.u32 %offset,%tmp,129024;
    add.u64 %src,%src,%offset;
    ld.global.s64 %k0, [%state+0];''',1)
    src=src.replace('add.u64 %trace,%trace,65536;', 'mul.wide.u32 %offset,%nc,256; add.u64 %trace,%trace,%offset;')
    Path(name+'Grid.ptx').write_text(src)
    # Separate untimed build. Count warp lifetimes from the first to the last lane.
    src=src.replace('    ld.param.u64 %state,','''    .reg .b64 %beginTime,%endTime;
    mov.u64 %beginTime,%globaltimer;
    ld.param.u64 %state,''',1)
    src=src.replace('    ret;', '''    mov.u64 %endTime,%globaltimer;
    st.global.u64 [%trace+2224],%beginTime;
    st.global.u64 [%trace+2232],%endTime;
    ret;''')
    Path(name+'Clock.ptx').write_text(src)
