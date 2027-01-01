import numpy as np
import sys
from pathlib import Path

a = np.fromfile('bold.raw','<i8').reshape(26,292)[:,:146]
bank = np.memmap('bank','<i8','r',shape=(21861,409))
rows = np.vstack((bank[-26:],bank[:21835][bank[:21835,128]<0]))
assert rows.shape == (383,409)
rows[:,80:] = 0
for row, y in zip(rows,a):
    l,j,k = min((np.sum((16*y[2:73]-k*y[1:72]-j*y[:71])**2),j,k)
                for j in (-16,0) for k in range(j-16,17-j))
    var = max(1,l//(256*71))
    losses = sorted(np.sum((16*y[t+8:t+15]-k*y[t+7:t+14]-j*y[t+6:t+13])**2)
                    for t in range(73,132))
    assert row[408] == 0 and row[15] == 16
    row[408] = np.clip((losses[53]+var-1)//var,8193,131072)
rows.tofile('cases')
ptx = Path(sys.argv[1]).read_text()
assert ptx.count('%tile,1024') == 3
ptx = ptx.replace('%tile,1024','%tile,6')
needle = 'vote.sync.ballot.b32 %mask,%eligible,0xffffffff;'
assert ptx.count(needle)==1
ptx = ptx.replace(needle,needle+'''
.reg .b64 %hot;
selp.s64 %hot,1,0,%eligible;
st.global.s64 [%trace+2232],%hot;''')
needle = 'age15: mul.lo.s64 %u,%var,131072;'
assert ptx.count(needle)==1
for name,op in [('fixed','age15: bra deferFit;'),('k1',needle),
                ('cal','''age15: mov.s64 %u,131072;
setp.eq.s64 %p,%w,16;
@%p ld.global.s64 %u,[%recordBase+3264];
mul.lo.s64 %u,%var,%u;''')]:
    Path(name+'.ptx').write_text(ptx.replace(needle,op))
