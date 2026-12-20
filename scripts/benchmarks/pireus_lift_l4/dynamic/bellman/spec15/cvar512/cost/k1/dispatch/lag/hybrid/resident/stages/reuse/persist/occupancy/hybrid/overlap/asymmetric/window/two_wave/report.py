"""Verify frozen protocol, paired schedule, claims and rollback coverage."""
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

arms = ['W32','B','Serial','W464','D','W58','Lagged','W116','W232']
windows = [32,58,116,232,464]


def save(name,rows):
    with open(name+'.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        for r in rows:
            out.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})


def audit():
    p=Path(__file__).resolve().parent
    for line in Path('protocol.sha').read_text().splitlines():
        digest,name=line.split()
        assert sha256((p/name).read_bytes()).hexdigest()==digest
    manifest=Path('tested.sha').read_text()
    assert manifest.startswith(Path('waves.sha').read_text())
    assert sha256(Path('waves.sha').read_bytes()).hexdigest()+'  waves.sha' in Path('frozen.sha').read_text().splitlines()
    with open('wavespanel.csv') as f:
        ids=[int(r['seed']) for r in csv.DictReader(f)]
    assert ids==sorted(set(ids)) and set((i-7471104)//1048576 for i in ids)==set(range(1850,1866))
    log=Path('waves.log').read_text().splitlines()
    assert log[-1]=='PASS'
    assert all(line.split()[1]+': OK' in log for line in manifest.splitlines())
    new,=[line.split() for line in log if line.startswith('fresh ')]
    assert int(new[1])==len(ids)
    controls={21835:357,len(ids):int(new[3].split('=')[1])}
    expected=[(n,u,0,-1) for n in controls for u in range(len(arms))]
    for n in controls:
        for u in (0,2,3,5,6,7,8):
            expected.extend((n,u,k,forced) for k in range(1 if u==2 else 2) for forced in (0,1))
    schedule=[(g,d,p,i) for d in (2,4,8,16,32,64) for g in (0,1)
              for p in range(7) for i in range(-3 if g and p else 0,d)]
    checks,rows,claims=[],[],{}
    full=0
    for line in log:
        f=line.split()
        if f[0]=='rollback':
            guess,force,n,u,steps,route,count=map(int,f[1:])
            assert steps==250 and count==controls[n] and count>0
            checks.append((n,u,guess,force))
        if f[0]=='waves':
            w,h,b,first,final,ctrl=map(int,f[1:])
            assert w in windows and h in (0,1) and b in (0,1)
            assert first==(0 if h else w)
            assert final==(first if b else 1024+464)
            if ctrl:
                full+=1
            else:
                assert w not in claims
                claims[w]=(h,b,first,final)
        if f[0]!='batch':
            continue
        g,d,p,i,pct,align,e,active,path,votes,hits,compact,prev=map(int,f[1:14])
        assert (g,d,p,i)==schedule[len(rows)]
        if p==i==0:
            last=0
        assert last==prev and path in (0,1)
        last=path
        raw=list(map(float,f[14:]))
        assert len(raw)==81 and min(raw)>0
        t=[median(raw[j:j+9]) for j in range(0,81,9)]
        chosen=t[4] if path else t[1]
        best=min(t[4],t[1])
        kind='steady' if i>0 else 'initial' if not p else 'ramp' if g else 'abrupt'
        row=dict(gradual=g,dwell=d,phase=p,age=i,kind=kind,pct=pct/4,aligned=align/4,
                 eligible=e,warps=active,votes=votes,hits=hits,compact=compact,
                 transition='BD'[prev]+'BD'[path],chosen=chosen,oracle=best,
                 selection=chosen-best,**dict(zip(arms,t)))
        for w in windows:
            h,b,first,final=claims.pop(w)
            assert (h,b)==(prev,path)
            row[f'W{w}_first']=first
            row[f'W{w}_cursor']=final
        rows.append(row)
    assert sorted(expected)==sorted(checks) and not claims and full==50
    assert len(rows)==len(schedule)==1872
    print('PASS',len(checks),'rollback controls',controls,len(rows),'paired batches')
    return rows


def summarize(rows):
    summary=[]
    for k in ['all','ramp','BD','BB','DB','DD','BD_real','BB_real','abrupt','steady','initial',2,4,8,16,32,64]:
        group=[r for r in rows if k in ('all',r['kind'],r['transition'],r['dwell'])
               or (k==r['transition']+'_real' and (r['phase'],r['age'])!=(0,0))]
        def avg(key):
            return mean(r[key] for r in group)
        for name in ['Serial','Lagged','W32','W58','W116','W232','W464']:
            t=avg(name)
            delta=[r[name]-r['Lagged'] for r in group]
            summary.append(dict(group=k,arm=name,n=len(group),mean_us=t,Mps=65536/t,
                vs_serial_us=t-avg('Serial'),vs_lagged_us=mean(delta),
                median_vs_lagged_us=median(delta),wins_vs_lagged=sum(x<0 for x in delta),
                selection_us=avg('selection'),total_us=t-avg('oracle'),
                dispatch_us=t-avg('chosen')))
    return summary


rows=audit()
save('batches',rows)
summary=summarize(rows)
assert summary[7]['n']==144
save('summary',summary)
