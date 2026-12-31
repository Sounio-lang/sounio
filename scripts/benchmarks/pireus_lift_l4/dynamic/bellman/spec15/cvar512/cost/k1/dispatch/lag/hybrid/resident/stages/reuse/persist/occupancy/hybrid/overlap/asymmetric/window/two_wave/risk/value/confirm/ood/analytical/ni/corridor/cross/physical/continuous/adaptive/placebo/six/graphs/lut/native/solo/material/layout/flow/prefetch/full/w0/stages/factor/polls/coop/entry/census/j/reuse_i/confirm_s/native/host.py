"""Derive the deployment and strict mirror hosts from frozen native sources."""
from pathlib import Path
import re
import hashlib
import argparse

parser=argparse.ArgumentParser()
parser.add_argument('--startd',choices=['auto','i','s'],default='auto')
parser.add_argument('--arch',choices=['x86_64','aarch64'],default='x86_64')
args=parser.parse_args()
requested=['auto','i','s'].index(args.startd)

for mirror in [True,False]:
    src = Path('confirm.sio' if mirror else 'gp2_w0_l4.sio').read_text()
    assert hashlib.sha256(src.encode()).hexdigest()==('433955fc8dc9198720f43fe9bf1116a909fd975ad0036874a8d6f9cdf1284bcd' if mirror else 'dc47f143dc3edfd67ffab0503d4044fd32f5e96b8a529349a4dd12e63d1bbe17')
    src='use hetero::gp2_startd::{gp2_startd}\n'+src
    src=src.replace('Flow0.cubin','Fast16.cubin').replace('IndirectFlow250.cubin','Fast250.cubin')
    src=re.sub(r'module_fn\(g,"IndirectStartD\d+.cubin","dyn"\)','gp2_startd(g,steps,false,true)',src)
    if mirror:
        i=src.index('        let fast = if steps')
        j=src.index('        if pathFinal == 0',i)
        src=src[:i]+'''        let fast = read_i64(p,26)
        let pathInitial = gp2_startd(&g,steps,true,false)
        if pathInitial == 0 { return 66 }
        let pathFinal = gp2_startd(&g,steps,false,false)
'''+src[j:]
    else:
        assert src.count('gp2_startd(g,steps,false,true)')==2
        src=src.replace('::{gp2_startd}', '::{gp2_startd_select}')
        src=src.replace('gp2_startd(g,steps,false,true)',f'gp2_startd_select(g,steps,{requested})')
    if args.arch=='aarch64':
        # clock_gettime, read, mmap. Madaros syscall6 expects native Linux numbers.
        for x86,arm,count in [(228,113,1),(0,63,1),(9,222,2)]:
            assert src.count(f'syscall6({x86},')==count
            src=src.replace(f'syscall6({x86},',f'syscall6({arm},')
    name='mirror' if mirror else 'deploy'
    Path(name+'.sio').write_text(src)
