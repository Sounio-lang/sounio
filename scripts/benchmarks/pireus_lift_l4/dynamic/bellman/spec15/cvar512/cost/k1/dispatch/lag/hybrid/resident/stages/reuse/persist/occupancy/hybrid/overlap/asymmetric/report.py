"""Matched asymmetric costs. Transition groups always use confirmed routes."""
import csv
import hashlib
from pathlib import Path
from statistics import mean, median

arms=['Veto','B','Serial','Limited','D','DOnly','Lagged']
policies=['Lagged','DOnly','Veto','Limited','Serial']


def save(name,rows):
    with open(name+'.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        for r in rows:
            out.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})


def audit(short=False):
    p=Path(__file__).resolve().parent
    for line in Path('protocol.sha').read_text().splitlines():
        digest,name=line.split()
        assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest
    assert hashlib.sha256(Path('asym.sha').read_bytes()).hexdigest()+'  asym.sha' in Path('frozen.sha').read_text().splitlines()
    assert Path('tested.sha').read_text().startswith(Path('asym.sha').read_text())
    with open('unseen.csv') as f:
        ids=[int(r['seed']) for r in csv.DictReader(f)]
    assert ids==sorted(set(ids)) and set((i-7471104)//1048576 for i in ids)==set(range(2010,2026))
    log=Path('sensitivity.log' if short else 'asym.log').read_text().splitlines()
    manifest=Path('sensitivity.sha' if short else 'tested.sha').read_text().splitlines()
    if short:
        changes=set(manifest)-set(Path('tested.sha').read_text().splitlines())
        assert {r.split()[1] for r in changes}=={'asym','Veto.cubin'}
    assert log[-1]=='PASS'
    assert all(line.split()[1]+': OK' in log for line in manifest)
    new,=[line.split() for line in log if line.startswith('fresh ')]
    assert int(new[1])==len(ids)
    controls={21835:357,len(ids):int(new[3].split('=')[1])}
    expected=[(n,u,int(u==5),-1) for n in controls for u in range(7)]
    for n in controls:
        for u,guesses in {0:[0,1,2],2:[0],3:[0,1],5:[1],6:[0,1]}.items():
            expected.extend((n,u,k,forced) for k in guesses for forced in (0,1))
    schedule=[(g,d,p,i) for d in (2,4,8,16,32,64) for g in (0,1)
              for p in range(7) for i in range(-3 if g and p else 0,d)]
    checks=[]
    if short:
        schedule=schedule[:250]
    rows=[]
    for line in log:
        f=line.split()
        if f[0]=='rollback':
            guess,force,n,u,steps,route,count=map(int,f[1:])
            assert steps==250 and count==controls[n] and count>0
            checks.append((n,u,guess,force))
        if f[0]!='batch':
            continue
        g,d,p,i,pct,align,e,w,path,votes,hits,compact,prev,veto=map(int,f[1:15])
        assert (g,d,p,i)==schedule[len(rows)]
        if p==i==0:
            last=0
        assert last==prev and path in (0,1) and (veto==last or (veto==2 and last==0))
        last=path
        raw=list(map(float,f[15:]))
        assert len(raw)==63 and min(raw)>0
        t=[median(raw[j:j+9]) for j in range(0,63,9)]
        chosen=t[4] if path else t[1]
        best=min(t[4],t[1])
        kind='steady' if i>0 else 'initial' if not p else 'ramp' if g else 'abrupt'
        rows.append(dict(gradual=g,dwell=d,phase=p,age=i,kind=kind,pct=pct/4,aligned=align/4,
                         eligible=e,warps=w,votes=votes,hits=hits,compact=compact,
                         transition='BD'[prev]+'BD'[path],veto_guess='BDW'[veto],
                         chosen=chosen,oracle=best,selection=chosen-best,**dict(zip(arms,t))))
    assert sorted(expected)==sorted(checks)
    assert len(rows)==len(schedule)==(250 if short else 1872)
    print('PASS',len(checks),'rollback controls',controls,len(rows),'paired batches')
    return rows


def summarize(rows):
    summary=[]
    for k in ['all','ramp','BD','DB','BB','DD','abrupt','steady','initial','vetoed',2,4,8,16,32,64]:
        group=[r for r in rows if k in ('all',r['kind'],r['transition'],r['dwell'])
               or (k=='vetoed' and r['veto_guess']=='W')]
        if not group:
            continue
        def avg(key):
            return mean(r[key] for r in group)
        for name in policies:
            guess=[{'Veto':r['veto_guess'],'DOnly':'D','Serial':'W'}.get(name,r['transition'][0]) for r in group]
            misses=sum(g!='W' and g!=r['transition'][1] for g,r in zip(guess,group))
            t=avg(name)
            savings=[r['Lagged']-r[name] for r in group]
            summary.append(dict(group=k,arm=name,n=len(group),mean_us=t,Mps=65536/t,
                                gain_pct=100*(avg('Lagged')/t-1),vs_serial_us=t-avg('Serial'),
                                saved_us=mean(savings),median_saved_us=median(savings),
                                wins=sum(x>0 for x in savings),waits=guess.count('W'),corrections=misses,
                                dispatch_us=t-avg('chosen'),selection_us=avg('selection'),total_us=t-avg('oracle')))
    return summary


rows=audit()
save('batches',rows)
summary=summarize(rows)
assert summary[5]['n']==144
save('summary',summary)
if Path('sensitivity.log').exists():
    short=audit(True)
    for old,new in zip(rows,short):
        for k in old:
            if k not in arms+['selection','oracle','chosen','veto_guess']:
                assert old[k]==new[k]
    save('sensitivity',summarize(short))
