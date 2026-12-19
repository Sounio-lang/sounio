"""Check instrumented replays and distinguish overlap from net savings."""
from pathlib import Path
import csv
from statistics import mean

with open('paired.csv') as f:
    rows=list(csv.DictReader(f))[:250]
expected={(int(r['gradual']),int(r['dwell']),int(r['phase']),int(r['age'])):r for r in rows}
file=Path('trace/clock.log') if Path('trace/clock.log').exists() else Path('clock.log')
lines=file.read_text().splitlines()
assert lines[-1]=='PASS'
seen=set()
traces=[]
for line in lines:
    if not line.startswith('trace '):
        continue
    g,d,p,i,u,guess,path,span,overlap,tiles=map(int,line.split()[1:])
    k=g,d,p,i
    r=expected[k]
    assert u in [5,6] and (k,u) not in seen
    seen.add((k,u))
    assert r['path']=='BD'[path] and (guess==0 if u==5 else r['prediction']=='BD'[guess])
    assert 0<=overlap<=span and span>0 and tiles>0
    traces.append(dict(arm='Concurrent' if u==5 else 'Lagged',kind=r['kind'],
                       correct=path==guess,span=span,overlap=overlap))
assert len(seen)==500
with open('clocks.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['arm','group','n','probe_us','overlap_us','overlap_pct'])
    for arm in ('Concurrent','Lagged'):
        for key in ('all','correct','wrong','ramp'):
            sub=[r for r in traces if r['arm']==arm and key in ('all',r['kind'],'correct' if r['correct'] else 'wrong')]
            span=mean(r['span'] for r in sub)
            overlap=mean(r['overlap'] for r in sub)
            w.writerow([arm,key,len(sub),round(span/1000,5),round(overlap/1000,5),round(100*overlap/span,4)])
print('PASS',len(seen),'instrumented replays')
