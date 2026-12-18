"""Post hoc audit of frozen synthetic C events. Run inside the build directory."""
import gzip
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

def read(arm):
    lines=Path(arm+'.csv').read_text().splitlines()
    y=np.fromstring(lines[0],sep=',',dtype=int)
    a=np.loadtxt(lines[1:],delimiter=',',dtype=int)
    forecasts=a[:,26:]
    assert np.array_equal(((y-forecasts)**2).sum(axis=1)[:-1],a[:-1,0])
    assert np.array_equal(a[241,2:42],a[0,2:42])
    return y,a,forecasts

y,fixed,f=read('Fixed16')
ys,spec,s=read('Spec')
yg,guard,g=read('Guard')
assert np.array_equal(y,ys) and np.array_equal(y,yg)
assert np.array_equal(guard[0,2:26],fixed[0,2:26])
assert np.array_equal(g[0,16:],f[0,16:]) and g[0,15]==s[0,15]
assert list(fixed[0,14:17])==[0,0,2925] and list(spec[0,14:17])==[-44,-44,2925]
assert np.array_equal(fixed[240,14:17],spec[0,14:17]) and np.array_equal(spec[240,14:17],fixed[0,14:17])
assert np.array_equal(g[0,:16],s[0,:16])
assert np.array_equal(f[0,:15],s[0,:15])
for arm,a,p in [('Fixed16',fixed,f),('Spec',spec,s),('Guard',guard,g)]:
    print(arm,'action',a[0,1],'SSE',a[0,0],'RMSE',np.sqrt(a[0,0]/250))
    if arm=='Guard':
        continue
    k,j=a[0,19:21]
    A=np.array([[k/16,j/16],[1,0]])
    gain=np.array([np.linalg.norm(np.linalg.matrix_power(A,h),2) for h in range(1,235)])
    print('k,j',k,j,'rho',max(abs(np.linalg.eigvals(A))),'peak',gain.max(),'h',gain.argmax()+1,'end',gain[-1])
    num=k*y[15:-1]+j*y[14:-2]
    base=np.sign(num)*((abs(num)+8)//16)
    print('SSE17+ with controller, without, swapped',*((y[16:]-v)@(y[16:]-v) for v in (p[0,16:],base,p[240,16:])))
    delta=p[1:235,16:]-p[0,16:]
    assert np.array_equal(np.diag(delta),np.ones(234)) and not np.tril(delta,-1).any()
    norms=np.linalg.norm(delta,axis=1)
    print('fast+1 peak',abs(delta).max(),'L2 median/max',np.median(norms),norms.max(),'max L2 start',norms.argmax()+17)
    for idx,name in [(1,'fast+'),(235,'fast-'),(236,'vel+'),(237,'vel-'),(238,'ema+'),(239,'ema-')]:
        d=p[idx,16:]-p[0,16:]
        print(name,'peak',abs(d).max(),'energy',d@d,'changed',np.count_nonzero(d))
print('excess 16,17+',guard[0,0]-fixed[0,0],spec[0,0]-guard[0,0])
# Last occurrence per seed is the speculative policy. First is Fixed16.
events={}
rows={}
with gzip.open(sys.argv[1],'rt') as stream:
    for line in stream:
        r=list(map(int,line.split(',')))
        if len(r)==8 and r[1]==288:
            rows.setdefault(r[0],[]).append(r)
        elif len(r)>8 and r[5]==288:
            events[r[1]]=r[:4]
accepted=[seed for seed,rs in rows.items() if rs[-1][-1]==1]
assert len(accepted)==74
data=''.join(' '.join(map(str,events[i]))+'\n' for i in accepted)
pairs=subprocess.check_output(['./cohort'],input=data,text=True).splitlines()
counts=np.zeros((2,2),int)
change=0
with open('audit.csv','w') as out:
    print('seed,k15,j15,k16,j16,veto,excess_sse',file=out)
    for i,line in zip(accepted,pairs,strict=True):
        pair=list(map(int,line.split()))
        if i==225575395:
            assert pair==[28,-16,13,0]
        flag=int(subprocess.check_output(['./guard'],input=struct.pack('<4q',*pair)))
        ref,late,trial=rows[i]
        assert trial==late
        excess=trial[3]-ref[3]
        counts[flag,int(excess>0)]+=1
        change+=flag*(trial[5]-ref[5]-excess)
        print(i,*pair,flag,excess,sep=',',file=out)
print('rows keep/veto, columns nonloss/loss',counts,'change SSE',change)
