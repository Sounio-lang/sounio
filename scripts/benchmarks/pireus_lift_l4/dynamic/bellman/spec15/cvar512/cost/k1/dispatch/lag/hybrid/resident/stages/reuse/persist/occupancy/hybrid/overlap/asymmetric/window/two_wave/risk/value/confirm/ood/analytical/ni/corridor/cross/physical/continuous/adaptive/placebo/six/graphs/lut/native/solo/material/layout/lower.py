"""Derive the compact, columnar and warp-grouped paths from frozen D."""
from pathlib import Path
import re

def columns(s):
    assert s.count('%offset,%tmp,3272;')==s.count('add.u64 %src,%recordBase,136;')==1
    s=s.replace('%offset,%tmp,3272;', '%offset,%tmp,8;')
    s=s.replace('add.u64 %recordBase,%recordBase,%offset;', '''.reg .b64 %sampleRow;
    mul.wide.u32 %sampleRow,%tmp,504;
    add.u64 %sampleRow,%recordBase,%sampleRow;
    add.u64 %recordBase,%recordBase,%offset;''')
    s=s.replace('add.u64 %src,%recordBase,136;', 'add.u64 %src,%sampleRow,4836704;')
    s,n=re.subn(r'\[%recordBase\+(\d+)\]',lambda m:f'[%recordBase+{int(m[1])*35564}]',s)
    assert n in (17,34)
    return s

def grouped(s):
    address='mul.wide.u32 %offset,%i,136; add.u64 %state,%state,%offset;'
    assert s.count(address)==1
    s=s.replace(address,'')
    s=s.replace('ld.param.u64 %original,[initial]; add.u64 %original,%original,%offset;', '')
    # Index the map physically once, then recover the logical output index
    # before computing state, trace, queue and decision addresses.
    start=s.index('    mul.wide.u32 %offset,%i,2;')
    end=s.index('    ld.param.u64 %recordBase,[bank];',start)
    return s[:start]+'''    mul.wide.u32 %offset,%i,4;
    add.u64 %laneId,%laneId,%offset;
    ld.global.u32 %tmp,[%laneId+131072];
    and.b32 %i,%tmp,65535;
    shr.u32 %tmp,%tmp,16;
    '''+address+'\n'+s[end:]

for path in sorted(Path('.').glob('Indirect*.ptx')):
    name=path.name.removeprefix('Indirect')
    s=path.read_text()
    Path('Compact'+name).write_text(s.replace('%offset,%tmp,3272;', '%offset,%tmp,640;'))
    col=columns(s)
    Path('Column'+name).write_text(col)
    if name.startswith(('Flow','StartD','RetryD')):
        col=grouped(col)
    Path('Grouped'+name).write_text(col)
