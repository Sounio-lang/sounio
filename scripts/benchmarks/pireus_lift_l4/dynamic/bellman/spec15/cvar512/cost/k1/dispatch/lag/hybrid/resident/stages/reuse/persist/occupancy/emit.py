"""Scale the parent's tile and shared layout without changing input strides."""
from pathlib import Path
import re
import runpy

runpy.run_path(str(Path(__file__).resolve().parents[1]/'emit.py'))
for steps in ('','16'):
    src = Path('Persist'+steps+'.ptx').read_text()
    for n in (64,128,256):
        s = src.replace('payload[26624]',f'payload[{13*8*n}]')
        s = s.replace('%tile,256;',f'%tile,{65536//n};')
        s = s.replace('%tile,256,%lane;',f'%tile,{n},%lane;')
        def resize(m):
            offset = int(m[2])
            assert offset%2048==0
            return m[1]+str(offset//256*n)
        s,count = re.subn(r'(\[%(?:mine|worker)\+)(\d+)',resize,s)
        assert count==26 and (n!=256 or s==src)
        Path(f'T{n}_{steps or 250}.ptx').write_text(s)
