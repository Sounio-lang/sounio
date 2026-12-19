"""Audit controller paths, escalation and latency from the raw event log."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

arms = ['B','D','current','lag','S1','S2','S4','S8','S16']
calibration = Path('../../policy')
if not calibration.exists():
    calibration = Path('policy')
points = [list(map(float,s.split()[1:])) for s in calibration.read_text().splitlines()
          if s.startswith('65536 ')]
assert len(points)==38


def predict(e,w,size):
    return min(points,key=lambda p:(p[0]-e/size)**2+(p[1]-32*w/size)**2)[2]


def write(name,records):
    with open(name,'w') as f:
        out=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        out.writeheader()
        out.writerows(records)


def parse():
    lines=Path('hybrid.log').read_text().splitlines()
    assert lines[-1]=='PASS'
    controls=defaultdict(list)
    rows=[]
    history={}
    schedule=[(20,0),(360,0),(20,0),(20,4),(360,4),(360,0),(20,0)]
    for line in lines:
        fields=line.split()
        if fields[0]=='rollback':
            size,u,p,r=map(int,fields[1:])
            assert (size,r) in [(21835,357),(688,11)]
            controls[size,u].append(p)
        if fields[0]!='batch':
            continue
        ramp,d,phase,i,pct4,group4,e,w=map(int,fields[1:9])
        path=list(map(int,fields[9:18]))
        info=list(map(int,fields[18:33]))
        values=list(map(float,fields[33:]))
        assert len(values)==81 and min(values)>0
        assert path[:2]==[0,1] and set(path)<={0,1}
        times=[median(values[k:k+9]) for k in range(0,81,9)]
        a,b=schedule[max(phase-1,0)],schedule[phase]
        frac=1+min(0,i)/4
        assert (pct4,group4)==tuple(x+(y-x)*frac for x,y in zip(a,b))
        assert e==(65536*pct4+200)//400 and 0<w<=min(e,2048)
        kind='initial' if phase==0 and i==0 else 'steady' if i>0 else (
            'density' if a[0]!=b[0] else 'grouping')
        row=dict(mode='gradual' if ramp else 'abrupt',dwell=d,phase=phase,
                 age=i,kind=kind,percent=pct4/4,grouped=group4/4,
                 eligible=e,warps=w,oracle=min(times[:2]))
        key=(ramp,d)
        previous=history.get(key,[False]*9)
        gain=predict(e,w,65536)
        for u,name in enumerate(arms):
            prior=previous[u]
            if u==3:
                assert path[u]==prior
            if u>=4:
                lanes,active,esc=info[(u-4)*3:(u-3)*3]
                size=32*(1<<(u-4))
                assert 0<=active<=size//32 and active<=lanes<=32*active
                assert esc==((predict(lanes,active,size)>0)!=prior)
                assert path[u]==(path[2] if esc else prior)
                row[name+'_escalate']=esc
            row[name+'_path']=path[u]
            row[name]=times[u]
            row[name+'_selection']=times[path[u]]-row['oracle']
        history[key]=[gain>20 or (gain>=-20 and bool(v)) for v in path]
        rows.append(row)
    assert len(controls)==18 and all(len(v)==2 for v in controls.values())
    # The incoming route is forced. A sentinel can override it with the current probe.
    for n in (21835,688):
        assert controls[n,0]==[0,0] and controls[n,1]==[1,1] and controls[n,3]==[0,1]
        for u in range(4,9):
            assert all(p in (prior,controls[n,2][prior]) for prior,p in enumerate(controls[n,u]))
    expected=[(mode,d,p,i) for d in [2,4,8,16,32,64] for mode in ['abrupt','gradual']
              for p in range(7) for i in range(-3 if mode=='gradual' and p else 0,d)]
    assert [(r['mode'],r['dwell'],r['phase'],r['age']) for r in rows]==expected
    return rows


def summarize(rows):
    records=[]
    def group(mode,d,kind,subset):
        count=len(subset)
        ref=sum(r['current'] for r in subset)
        oracle=sum(r['oracle'] for r in subset)
        for name in arms:
            t=sum(r[name] for r in subset)
            sel=sum(r[name+'_selection'] for r in subset)
            esc=sum(r.get(name+'_escalate',0) for r in subset)
            rec=dict(mode=mode,dwell=d,kind=kind,arm=name,batches=count,
                     Mps=65536*count/t,mean_us=t/count,median_us=median(r[name] for r in subset),
                     gain_pct=100*(ref/t-1),excess_pct=100*(t/oracle-1),
                     regret_us=(t-oracle)/count,selection_us=sel/count,
                     overhead_us=(t-oracle-sel)/count,escalations=esc,
                     escalation_pct=100*esc/count if name.startswith('S') else '')
            records.append({k:round(v,4) if isinstance(v,float) else v for k,v in rec.items()})
    for mode in ['all','abrupt','gradual']:
        for d in [0,2,4,8,16,32,64]:
            seq=[r for r in rows if (not d or r['dwell']==d) and mode in ('all',r['mode'])]
            group(mode,d,'all',seq)
            group(mode,d,'transition',[r for r in seq if r['kind'] in ('density','grouping')])
            for k in ['density','grouping','steady']:
                group(mode,d,k,[r for r in seq if r['kind']==k])
    return records


if __name__=='__main__':
    rows=parse()
    write('batches.csv',rows)
    write('summary.csv',summarize(rows))
    conditional=[]
    for name in arms[4:]:
        for mode in ['all','abrupt','gradual']:
            for kind in ['all','transition','steady']:
                eligible=[r for r in rows if mode in ('all',r['mode']) and (
                    kind in ('all',r['kind']) or kind=='transition' and r['kind'] in ('density','grouping'))]
                for esc in [0,1]:
                    sub=[r for r in eligible if r[name+'_escalate']==esc]
                    if not sub:continue
                    overhead=[r[name]-r['oracle']-r[name+'_selection'] for r in sub]
                    conditional.append(dict(arm=name,mode=mode,kind=kind,escalated=esc,count=len(sub),
                        median_residual_us=round(median(overhead),3),
                        mean_residual_us=round(sum(overhead)/len(sub),3)))
    write('conditional.csv',conditional)
