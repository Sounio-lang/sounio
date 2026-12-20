"""Veto the next weak B prediction, or speculate one 58-tile wave."""
from pathlib import Path
import re

table=[float(r.split()[3]) for r in Path('policy').read_text().splitlines()
       if r.split()[0]=='65536']
s=Path('Publish.ptx').read_text()
paths=re.findall(r'@%lookup_p mov.u32 %lookup_path,(\d);',s)
assert list(map(int,paths))==[int(g>0) for g in table]
values=iter(1 if g>0 else 2 if g>=-42.08 else 0 for g in table)
s,count=re.subn(r'@%lookup_p mov.u32 %lookup_change,\d;',
                lambda _: f'@%lookup_p mov.u32 %lookup_change,{next(values)};',s)
assert count==len(table)
s=s.replace('    ld.global.u32 %lookup_last,','    st.global.u32 [%lookup_c+40],%lookup_change;\n    ld.global.u32 %lookup_last,')
Path('Veto.ptx').write_text(s)
for n in (16,250):
    s=Path(f'StartB{n}.ptx').read_text()
    assert s.count('bar.sync 0; bra tileLoop;')==1
    Path(f'Wave{n}.ptx').write_text(s.replace('bar.sync 0; bra tileLoop;', 'ret;'))
    # Continue from work counter 58 on B hits, 0 on D to B corrections.
    s=Path(f'RetryB{n}.ptx').read_text()
    assert s.count('[%offset+36]')==1
    Path(f'Resume{n}.ptx').write_text(s.replace('[%offset+36]', '[%offset+0]'))
