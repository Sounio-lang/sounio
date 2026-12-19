"""Audit GPU4 paths against 43187 and reconcile GPU stage times to clean totals."""
from pathlib import Path
from statistics import median, mean
from collections import Counter
import sys
import csv

arms=['B','D','GPU4','Precomputed','Fused','Graph']
stages=['reset_probe','probe_or_fused','lookup','reset_queue','direct','select','gather']
parent=Path(sys.argv[1]) if len(sys.argv)>1 else Path('..')


def write(name,records):
    with open(name,'w') as f:
        out=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        out.writeheader()
        for row in records:
            out.writerow({k:round(v,5) if isinstance(v,float) else v for k,v in row.items()})


def parse():
    prev=(parent/'resident.log').read_text().splitlines()
    assert prev[0]=='JOB=43187' and prev[-1]=='PASS'
    old=[s.split() for s in prev if s.startswith('batch ')]
    assert len(old)==1872
    assert set((parent/'resident.sha').read_text().splitlines()[1:]) <= set(Path('stages.sha').read_text().splitlines())
    log=Path('stages.log').read_text().splitlines()
    assert log[-1]=='PASS'
    controls=Counter()
    batches=[]
    stamps=[]
    for line in log:
        f=line.split()
        if f[0]=='rollback':
            n,u,instrumented,path,count=map(int,f[1:])
            assert (n,count) in [(21835,357),(688,11)]
            controls[n,u,instrumented]+=1
        if f[0]=='batch':
            prior=old[len(batches)]
            assert prior[1:9]==f[1:9]
            assert f[9]==prior[13] and f[10:12]==prior[15:17]
            ramp,d,p,i,x,g,e,w,path,votes,hits=map(int,f[1:12])
            t=list(map(float,f[12:]))
            assert len(t)==54 and min(t)>0
            clean=[median(t[k:k+9]) for k in range(0,54,9)]
            kind='initial' if p==i==0 else 'steady' if i>0 else 'transition'
            row=dict(mode='gradual' if ramp else 'abrupt',dwell=d,phase=p,age=i,kind=kind,
                     percent=x/4,aligned=g/4,eligible=e,warps=w,path=arms[path],votes=votes,hits=hits,
                     selection=clean[path]-min(clean[:2]))
            for u,a in enumerate(arms):
                row[a]=clean[u]
            batches.append(row)
        if f[0]=='stamp':
            assert len(batches)==len(stamps)+1
            raw=list(map(float,f[1:]))
            assert len(raw)==126 and min(raw)>=0
            # Use the complete replay with median instrumented duration, retaining covariance.
            timing=[]
            for u,a in enumerate(arms):
                trials=[raw[k:k+7] for k in range(21*u,21*u+21,7)]
                active=({4},{3,5,6},set(range(7)),{3,4,5,6},{0,1,3,4,5,6},set(range(7)))[u]
                assert all({k for k,v in enumerate(t) if v>0}==active for t in trials)
                timing.append(sorted(trials,key=sum)[1])
            stamps.append(timing)
            for u,a in enumerate(arms[2:],2):
                residual=row[a]-row[arms[path]]
                delta=[x-y for x,y in zip(timing[u],timing[path])]
                row[a+'_residual']=residual
                for k,value in zip(stages,delta):
                    row[a+'_'+k]=value
                row[a+'_reconciliation']=residual-sum(delta)
    assert len(batches)==len(stamps)==len(old)
    assert all(controls[n,u,k]==1 for n in (688,21835) for u in range(6) for k in (0,1))
    return batches,stamps


def summarize(batches,stamps):
    grouped=[]
    profiles=[]
    def group(label,indices):
        subset=[batches[i] for i in indices]
        for u,a in enumerate(arms):
            absolute=[mean(stamps[i][u][k] for i in indices) for k in range(7)]
            profiles.append(dict(group=label,arm=a,**dict(zip(stages,absolute))))
            if u<2:continue
            def avg(k):
                return mean(r[k] for r in subset)
            t=avg(a)
            delta=[avg(a+'_'+k) for k in stages]
            residual=avg(a+'_residual')
            diff=avg(a+'_reconciliation')
            assert abs(sum(delta)+diff-residual)<1e-6
            paired=[r['GPU4']-r[a] for r in subset]
            grouped.append(dict(group=label,arm=a,n=len(indices),Mps=65536/t,mean_us=t,
                gain_pct=100*(avg('GPU4')/t-1),selection=avg('selection'),residual=residual,
                total_regret=residual+avg('selection'),saved_us=mean(paired),median_saved=median(paired),
                wins=sum(x>0 for x in paired),**dict(zip(stages,delta)),reconciliation=diff))
    group('all',list(range(len(batches))))
    for field in ['path','mode','kind','dwell']:
        for value in sorted(set(r[field] for r in batches)):
            group(f'{field}_{value}',[i for i,r in enumerate(batches) if r[field]==value])
    for mode in ['abrupt','gradual']:
        group(mode+'_transition',[i for i,r in enumerate(batches) if r['mode']==mode and r['kind']=='transition'])
        for d in [2,4,8,16,32,64]:
            group(mode+str(d),[i for i,r in enumerate(batches) if r['mode']==mode and r['dwell']==d])
    return grouped,profiles


if __name__=='__main__':
    batches,stamps=parse()
    summary,profiles=summarize(batches,stamps)
    write('batches.csv',batches)
    write('summary.csv',summary)
    write('profiles.csv',profiles)
