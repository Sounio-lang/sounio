"""Validate and aggregate the paired event timings, without fitting a new policy."""
from pathlib import Path
from statistics import median
import csv

def load(stage):
    log=Path(stage+'.log').read_text().splitlines()
    assert log[-1]=='PASS'
    rows=[]
    for line in log:
        if not line.startswith('cell '): continue
        _,n,d,g,h,e,w,probe,choice,*ts=line.split()
        t=list(map(float,ts))
        assert len(t)==(45 if stage=='test' else 30) and min(t)>0
        b,c=median(t[:15]),median(t[15:30])
        a=median(t[30:]) if stage=='test' else None
        rows.append((int(n),int(d),int(g),int(h),int(e),int(w),int(probe),int(choice),b,c,a))
    assert len(rows)==(254 if stage=='test' else 419)
    assert len(set(r[:4] for r in rows))==len(rows)
    with open(stage+'.csv','w') as f:
        out=csv.writer(f,lineterminator=chr(10))
        out.writerow('n target_per_mille grouped steps eligible warps probe packed B_us D_us adaptive_us'.split())
        out.writerows(rows)
    return rows

def compare(rows):
    b,d,a=[sum(r[i] for r in rows) for i in (8,9,10)]
    best=sum(min(r[8:10]) for r in rows)
    hit=sum(r[7]==(r[9]<r[8]) for r in rows)
    selected=sum(r[8+r[7]] for r in rows)
    n=sum(r[0] for r in rows)
    print(f'{hit}/{len(rows)} D={sum(r[7] for r in rows)} M/s B={n/b:.3f} D={n/d:.3f} adaptive={n/a:.3f} oracle={n/best:.3f} gains={b/a-1:+.2%}/{d/a-1:+.2%} regret={a/best-1:.2%} selection={selected/best-1:.2%}')
dev=load('dev')
test=load('test')
grid=[r for r in test if r[1]>0]
natural=[r for r in test if r[1]<0 and r[3]==16]
for tag,rs in [('grid',grid),('scattered',[r for r in grid if not r[2]]),('grouped',[r for r in grid if r[2]]),('natural',natural)]:
    print(tag,end=' ')
    compare(rs)
for r in natural: print(r)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
fig,axes=plt.subplots(2,1,figsize=(13,7.6),layout='constrained')
for group,ax in enumerate(axes):
    rows=[r for r in dev if r[1]>0 and r[2]==group]
    z=np.array([100*(r[8]/r[9]-1) for r in rows]).reshape(11,19)
    ax.imshow(z,aspect='auto',origin='lower',cmap='BrBG',vmin=-40,vmax=40)
    for (y,x),v in np.ndenumerate(z):
        ax.text(x,y,f'{v:+.0f}',ha='center',va='center',color='white' if abs(v)>24 else '#14263b',fontsize=8)
    ax.set_yticks(range(11),[f'{2**i:,}' for i in range(8,19)])
    ax.set_xticks(range(19),[f'{r[1]/10:g}' for r in rows[:19]])
    ax.set_ylabel('Decisões por lote')
    ax.set_title(['Elegíveis espalhados','Elegíveis agrupados por warp'][group],loc='left',fontsize=12)
axes[1].set_xlabel('Densidade alvo de elegíveis (%)  ·  mínimo de uma decisão elegível')
fig.suptitle('NVIDIA L4   |   Ganho de throughput de D sobre B (%)   ·   verde favorece D, marrom favorece B',fontsize=14)
fig.savefig('dispatch.png',dpi=145)
probed=[r for r in grid if r[6]]
print('probe delta us',median(r[10]-r[8+r[7]] for r in probed))
assert len(grid)==242 and len(natural)==11
for stage,expected in [('dev', ['357/21835']*2),('test',['11/688']*3)]:
    lines=Path(stage+'.log').read_text().splitlines()
    assert [l.split()[-1] for l in lines if l.startswith('rollback ')]==expected
assert Path('dev.sha').read_text().splitlines()[:8]==Path('test.sha').read_text().splitlines()[:8]
