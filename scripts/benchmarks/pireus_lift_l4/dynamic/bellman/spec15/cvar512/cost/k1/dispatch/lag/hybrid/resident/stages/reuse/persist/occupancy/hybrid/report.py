"""Paired timing, dispatch cost and rollback audit of the frozen hybrid."""
import csv
import hashlib
from pathlib import Path
from statistics import mean, median

arms = ['Fused','Persistent','Hybrid','Precomputed','D']


def write(file,rows):
    with open(file,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:round(x,6) if isinstance(x,float) else x for k,x in row.items()})


def audit():
    src=Path(__file__).resolve().parent
    for row in Path('protocol.sha').read_text().splitlines():
        digest,name=row.split()
        assert hashlib.sha256((src/name).read_bytes()).hexdigest()==digest
    assert hashlib.sha256(Path('hybrid.sha').read_bytes()).hexdigest()+'  hybrid.sha' in Path('frozen.sha').read_text().splitlines()
    assert Path('tested.sha').read_text().startswith(Path('hybrid.sha').read_text())
    with open('prospective.csv') as f:
        seeds=[int(r['seed']) for r in csv.DictReader(f)]
    assert len(seeds)==689 and seeds==sorted(set(seeds))
    assert set((i-7471104)//1048576 for i in seeds)==set(range(1900,1916))
    log=Path('hybrid.log').read_text().splitlines()
    assert log[-1]=='PASS' and 'fresh 689 eligible=16 rollback=11' in log
    assert all(s.split()[1]+': OK' in log for s in Path('tested.sha').read_text().splitlines())
    controls=[]
    schedule=[(g,d,p,i) for d in (2,4,8,16,32,64) for g in (0,1)
              for p in range(7) for i in range(-3 if g and p else 0,d)]
    rows=[]
    for s in log:
        f=s.split()
        if f[0]=='rollback':
            force,n,u,steps,route,count=map(int,f[1:])
            assert steps==250 and count=={21835:357,689:11}[n]
            controls.append((n,force,u))
        if f[0]!='batch':
            continue
        g,d,p,i,pct,aligned,e,w,path,votes,hits,packed=map(int,f[1:13])
        assert schedule[len(rows)]==(g,d,p,i) and path in (0,1)
        raw=list(map(float,f[13:]))
        assert len(raw)==45 and min(raw)>0
        t=[median(raw[k:k+9]) for k in range(0,45,9)]
        chosen=t[4] if path else t[1]
        oracle=min(t[4],t[1])
        kind='steady' if i>0 else 'initial' if not p else 'ramp' if g else 'abrupt'
        rows.append(dict(gradual=g,dwell=d,phase=p,age=i,kind=kind,pct=pct/4,aligned=aligned/4,
                         eligible=e,warps=w,path='D' if path else 'B',votes=votes,hits=hits,
                         packed_tiles=packed,**dict(zip(arms,t)),chosen=chosen,oracle=oracle,
                         probe=t[2]-t[3],guard=t[3]-chosen,dispatch=t[2]-chosen,
                         selection=chosen-oracle,total=t[2]-oracle))
    assert len(rows)==len(schedule)==1872
    assert sorted(controls)==sorted((n,force,u) for n in (21835,689)
                                     for force in (-1,0,1) for u in (range(5) if force<0 else [2]))
    return rows


rows=audit()
write('paired.csv',rows)
results=[]
costs=[]
for k in ('all','B','D','ramp','abrupt','steady','initial',2,4,8,16,32,64):
    sub=[r for r in rows if k in ('all',r['path'],r['kind'],r['dwell'])]
    def avg(key):
        return mean(r[key] for r in sub)
    for a in arms:
        t=avg(a)
        delta=[r['Fused']-r[a] for r in sub]
        results.append(dict(group=k,arm=a,n=len(sub),mean_us=t,Mps=65536/t,
                            gain_pct=100*(avg('Fused')/t-1),saved_us=mean(delta),
                            median_saved_us=median(delta),wins=sum(x>0 for x in delta)))
    cost={f'{f}_us':avg(f) for f in ('Hybrid','chosen','probe','guard','dispatch','selection','total','oracle')}
    assert abs(cost['dispatch_us']-cost['probe_us']-cost['guard_us'])<1e-6
    assert abs(cost['total_us']-cost['selection_us']-cost['dispatch_us'])<1e-6
    costs.append(dict(group=k,n=len(sub),**cost))
assert costs[3]['n']==144
write('summary.csv',results)
write('costs.csv',costs)
print('PASS',len(rows),'paired batches and',14,'rollback controls')
