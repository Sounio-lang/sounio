"""One independent process per job. Pair configurations before averaging."""
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import t
from config import modes,sizes,names,layout

archived=Path('rounds.csv').exists()
if archived:
    reference=Path('reference.sha').read_text().split()[0]
    with open('audit.csv') as f:
        hashes={(x['gpu'],int(x['job'])):x['sha256'] for x in csv.DictReader(f)}
    with open('rounds.csv') as f:
        raw=list(csv.DictReader(f))
else:
    expected=Path('expected.json').read_bytes()
    assert len(json.loads(expected))==54
def interval(x):
    y=np.log(x)
    h=t.ppf(.975,len(x)-1)*y.std(ddof=1)/np.sqrt(len(x))
    return np.exp(y.mean()+np.array([0,-h,h]))

with open('jobs.csv','w') as j,open('summary.csv','w') as out,open('ratios.csv','w') as ratios:
    rows,summary,paired=[csv.writer(f,lineterminator='\n') for f in (j,out,ratios)]
    rows.writerow('gpu job mode n layout banks ready_us bare_us undo_us Gsteps'.split())
    summary.writerow('gpu mode n layout Gsteps lo hi bare_Gsteps undo_us'.split())
    paired.writerow('gpu mode n comparison pct low high'.split())
    for gpu in ['l4','gb10']:
        data={}
        for job in range(6):
            if archived:
                assert hashes[gpu,job]==reference
                samples=[x for x in raw if x['gpu']==gpu and int(x['job'])==job]
            else:
                root=Path(gpu,str(job))
                assert (root/'observed.json').read_bytes()==expected
                with (root/'timings.csv').open() as f:
                    samples=list(csv.DictReader(f))
            assert len(samples)==54*12
            for x in samples:
                m,n,k=x['mode'],int(x['channels']),names.index(x['layout'])
                assert int(x['job'])==job and int(x['banks'])==layout(m,n,k)[0]
                key=(m,n,k,job,int(x['round']))
                assert key not in data
                data[key]=[float(x[a+'_us']) for a in ['ready','bare','undo']]
        for m in modes:
            results=[]
            for n in sizes:
                bylayout=[]
                for k,name in enumerate(names):
                    b=layout(m,n,k)[0]
                    us=np.array([np.median([data[m,n,k,i,r] for r in range(12)],axis=0) for i in range(6)])
                    assert np.isfinite(us).all() and us.min()>0
                    rate=b*n*8/1000/us[:,0]
                    bylayout.append(rate)
                    for i in range(6): rows.writerow([gpu,i,m,n,name,b,*us[i],rate[i]])
                    summary.writerow([gpu,m,n,name,*interval(rate),interval(b*n*8/1000/us[:,1])[0],np.median(us[:,2])])
                results.append(np.array(bylayout))
            for n,r in zip((*sizes,'pooled'),results+[np.exp(np.log(results).mean(0))]):
                for a,b in [(2,0),(2,1),(1,0)]:
                    pct=(interval(r[a]/r[b])-1)*100
                    paired.writerow([gpu,m,n,names[a]+'/'+names[b],*pct])
                    if a==2 and b==0:
                        print(gpu,m,n,*(round(x,2) for x in pct))

# Rollback is measured independently of the protected step. Pair by job
# and size before aggregating, as for the primary throughput endpoint.
with open('jobs.csv') as f:
    cells = list(csv.DictReader(f))
with open('pooled.csv','w') as f:
    output = csv.writer(f,lineterminator='\n')
    output.writerow('gpu mode measure layout mean lo hi native_vs_layout_pct low high'.split())
    for gpu in ('l4','gb10'):
        for mode in modes:
            group = {(x['layout'],int(x['job']),int(x['n'])): x for x in cells
                     if x['gpu']==gpu and x['mode']==mode}
            for measure in ('Gsteps','undo_us'):
                values = np.array([[[float(group[name,i,n][measure]) for n in sizes]
                                    for i in range(6)] for name in names])
                by_job = np.exp(np.log(values).mean(axis=2))
                for name, obs in zip(names,by_job):
                    ratio = 100*(interval(by_job[2]/obs)-1)
                    output.writerow([gpu,mode,measure,name,*interval(obs),*ratio])
