"""Paired costs of the three online arms and decision equivalence checks."""
import csv
import hashlib
from pathlib import Path
from statistics import mean,median

arms=['Fused','B','Current','Supplied','D','Concurrent','Lagged']
online=['Current','Concurrent','Lagged']


def write(name,rows):
    with open(name+'.csv','w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:round(x,6) if isinstance(x,float) else x for k,x in r.items()})


def read():
    p=Path(__file__).resolve().parent
    for s in Path('protocol.sha').read_text().splitlines():
        digest,name=s.split()
        assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest
    assert hashlib.sha256(Path('overlap.sha').read_bytes()).hexdigest()+'  overlap.sha' in Path('frozen.sha').read_text().splitlines()
    assert Path('tested.sha').read_text().startswith(Path('overlap.sha').read_text())
    with open('newpanel.csv') as f:
        seeds=[int(r['seed']) for r in csv.DictReader(f)]
    assert seeds==sorted(set(seeds))
    assert set((i-7471104)//1048576 for i in seeds)==set(range(1970,1986))
    log=Path('overlap.log').read_text().splitlines()
    assert log[-1]=='PASS'
    assert all(s.split()[1]+': OK' in log for s in Path('tested.sha').read_text().splitlines())
    fresh,=[s.split() for s in log if s.startswith('fresh ')]
    assert int(fresh[1])==len(seeds)
    counts={21835:357,len(seeds):int(fresh[3].split('=')[1])}
    schedule=[(g,d,p,i) for d in (2,4,8,16,32,64) for g in (0,1)
              for p in range(7) for i in range(-3 if g and p else 0,d)]
    rows=[]
    checks=[]
    last=0
    for line in log:
        f=line.split()
        if f[0]=='rollback':
            guess,force,n,u,steps,route,count=map(int,f[1:])
            assert steps==250 and count==counts[n] and count>0
            checks.append((n,u,guess,force))
        if f[0]!='batch':
            continue
        g,d,p,i,pct,group,e,w,path,votes,hits,packed,guess=map(int,f[1:14])
        assert schedule[len(rows)]==(g,d,p,i)
        if p==i==0:
            last=0
        assert guess==last and path in (0,1)
        last=path
        raw=list(map(float,f[14:]))
        assert len(raw)==63 and min(raw)>0
        t=[median(raw[k:k+9]) for k in range(0,63,9)]
        chosen=t[4] if path else t[1]
        best=min(t[1],t[4])
        kind='steady' if i>0 else 'initial' if not p else 'ramp' if g else 'abrupt'
        rows.append(dict(gradual=g,dwell=d,phase=p,age=i,kind=kind,pct=pct/4,grouped=group/4,
                         eligible=e,warps=w,path='BD'[path],votes=votes,hits=hits,compact=packed,
                         prediction='BD'[guess],switch=int(path!=guess),chosen=chosen,
                         oracle=best,selection=chosen-best,**dict(zip(arms,t))))
    expected=[(n,u,0,-1) for n in counts for u in range(7)]
    expected+=[(n,u,k,v) for n in counts for u in [2,5,6] for k in range(2 if u==6 else 1) for v in [0,1]]
    assert sorted(checks)==sorted(expected)
    assert len(rows)==len(schedule)==1872
    print('PASS',len(rows),'paired batches,',len(checks),'rollback controls',counts)
    return rows


rows=read()
write('paired',rows)
out=[]
for key in ('all','ramp','steady','abrupt','initial','B','D','hold','change','BD','DB',2,4,8,16,32,64):
    sub=[r for r in rows if key in ('all',r['kind'],r['path'],r['dwell'],
                                     'change' if r['switch'] else 'hold',r['prediction']+r['path'])]
    if not sub:
        continue
    def avg(k):
        return mean(r[k] for r in sub)
    probe=avg('Current')-avg('Supplied')
    for arm in online:
        t=avg(arm)
        saved=avg('Current')-t
        diff=[r['Current']-r[arm] for r in sub]
        out.append(dict(group=key,arm=arm,n=len(sub),us=t,Mps=65536/t,gain_pct=100*(avg('Current')/t-1),
                        median_saved_us=median(diff),wins=sum(x>0 for x in diff),
                        probe_reference_us=probe,saved_us=saved,saved_pct=100*saved/probe,
                        residual_us=t-avg('Supplied'),dispatch_us=t-avg('chosen'),
                        selection_us=avg('selection'),total_us=t-avg('oracle'),
                        corrections=sum(r['switch'] if arm=='Lagged' else int(r['path']=='D' and arm=='Concurrent') for r in sub)))
assert out[3]['n']==144
write('summary',out)
