"""Audit causal choices and compute total and selection-only regret."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

lines=Path('lag.log').read_text().splitlines()
assert lines[-1]=='PASS'
assert 'fresh 688 eligible=14 rollback=11' in lines
table=defaultdict(list)
for line in Path('../policy' if Path('../policy').exists() else 'policy').read_text().splitlines():
    n,e,w,gain=line.split()
    table[int(n)].append((float(e),float(w),float(gain)))
arms=['B','D','current','lag','hysteresis']
ctrl=defaultdict(list)
batches=[]
prev={}
for line in lines:
    if line.startswith('rollback '):
        _,n,u,path,roll=line.split()
        assert (n,roll) in [('688','11'),('21835','357')]
        ctrl[n,int(u)].append(int(path))
    if not line.startswith('batch '):continue
    fields=line.split()[1:]
    n,d,p,i,e,g,hot,warps,*path=map(int,fields[:13])
    ts=list(map(float,fields[13:]))
    assert len(ts)==75 and min(ts)>0 and path[:2]==[0,1]
    times=[median(ts[k:k+15]) for k in range(0,75,15)]
    last=prev.get((n,d))
    if last is None:
        assert p==i==0 and path[3:]==[0,0]
        kind='start'
    else:
        assert p*d+i==last['phase']*d+last['age']+1
        kind='steady' if i else 'density' if e!=last['percent'] else 'grouping'
        assert (e!=last['percent'])+(g!=last['grouped'])==int(i==0)
        for u,band in [(3,0),(4,20)]:
            gain=last['predicted_us']
            expected=1 if gain>band else 0 if gain< -band else last[arms[u]+'_path']
            assert path[u]==expected
    gain=min(table[n],key=lambda z:(z[0]-hot/n)**2+(z[1]-warps*32/n)**2)[2]
    row=dict(n=n,dwell=d,phase=p,age=i,percent=e,grouped=g,eligible=hot,warps=warps,
             kind=kind,predicted_us=gain,oracle=min(times[:2]))
    for u,a in enumerate(arms):
        row[a]=times[u]
        row[a+'_path']=path[u]
        row[a+'_selection']=times[path[u]]-row['oracle']
        row[a+'_switch']=int(last is not None and path[u]!=last[a+'_path'])
    batches.append(row)
    prev[n,d]=row
assert len(ctrl)==10 and all(len(x)==2 for x in ctrl.values())
assert all(set(ctrl[n,u])=={0,1} for n in ['688','21835'] for u in [3,4])
assert len(batches)==616 and len(prev)==8
with open('batches.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=batches[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(batches)
summary=[]
def report(label,rows):
    base=sum(r['oracle'] for r in rows)
    ref=sum(r['current'] for r in rows)
    for a in arms:
        t=sum(r[a] for r in rows)
        v=dict(group=label,arm=a,count=len(rows),Mps=sum(r['n'] for r in rows)/t,
               mean_us=t/len(rows),median_us=median(r[a] for r in rows),
               gain_pct=100*(ref/t-1),excess_pct=100*(t/base-1),
               excess_us=(t-base)/len(rows),selection_us=sum(r[a+'_selection'] for r in rows)/len(rows),
               switches=sum(r[a+'_switch'] for r in rows))
        summary.append({k:round(x,4) if isinstance(x,float) else x for k,x in v.items()})
def transition(r):return r['kind'] in ('density','grouping')
report('all',batches)
for group in ('steady','density','grouping','transition'):
    report(group,[r for r in batches if (transition(r) if group=='transition' else r['kind']==group)])
for d in [2,12]:
    report('dwell'+str(d),[r for r in batches if r['dwell']==d])
for n in sorted(table):
    rows=[r for r in batches if r['n']==n]
    if rows:
        report(str(n),rows)
        report(str(n)+'_switch',[r for r in rows if transition(r)])
with open('summary.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=summary[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(summary)
