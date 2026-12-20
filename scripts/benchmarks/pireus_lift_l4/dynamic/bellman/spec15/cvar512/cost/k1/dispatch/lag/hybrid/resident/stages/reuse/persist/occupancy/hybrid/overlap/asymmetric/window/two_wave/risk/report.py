"""Verify frozen protocol, paired schedule, claims and rollback coverage."""
import csv, json, sys
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

arms = ['Risk32','B','Serial','Risk232','D','Adaptive','Lagged']
policies = ['Risk32','Risk232','Adaptive']
ablation='--ablation' in sys.argv
base=Path('..' if ablation else '.')
if ablation:
    arms.append('Masked')
    policies.append('Masked')
reps=8 if ablation else 9
ref='Masked' if ablation else 'Lagged'
model=json.loads((base/'model.json').read_text())
for line in (base/'frozen.sha').read_text().splitlines():
    digest,name=line.split()
    if name!='generateNew':
        assert sha256((base/name).read_bytes()).hexdigest()==digest


def predict(features,b):
    if b:
        return 0,[0]*3
    tree=model['tree']
    while 'j' in tree:
        tree=tree['left' if features[tree['j']]<=tree['x'] else 'right']
    score=round((tree['k']+1)*100000/(tree['n']+2))
    def cost(w):
        hit,miss=model['cost_ns'][str(w)]
        return (100000-score)*hit+score*miss
    return score,[min(opts,key=cost) for opts in [(0,32),(0,232),(0,32,232)]]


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
    if ablation:
        def hashes(text):
            return {n:h for h,n in (line.split() for line in text.splitlines())}
        old,new=hashes((base/'tested.sha').read_text()),hashes(manifest)
        assert old.keys()==new.keys()
        assert {n for n in old if old[n]!=new[n]}=={'Predict.cubin','risk'}
    else:
        assert manifest.startswith(Path('risk.sha').read_text())
    assert sha256((base/'risk.sha').read_bytes()).hexdigest()+'  risk.sha' in (base/'frozen.sha').read_text().splitlines()
    with open(base/'riskpanel.csv') as f:
        ids=[int(r['seed']) for r in csv.DictReader(f)]
    assert ids==sorted(set(ids)) and set((i-7471104)//1048576 for i in ids)==set(range(1880,1896))
    log=Path('risk.log').read_text().splitlines()
    assert log[-1]=='PASS'
    assert all(line.split()[1]+': OK' in log for line in manifest.splitlines())
    new,=[line.split() for line in log if line.startswith('fresh ')]
    assert int(new[1])==len(ids)
    controls={21835:357,len(ids):int(new[3].split('=')[1])}
    expected=[(n,u,0,-1) for n in controls for u in range(len(arms))]
    for n in controls:
        for u in (0,2,3,5,6)+((7,) if ablation else ()):
            expected.extend((n,u,k,forced) for k in ([0] if u==2 else [0,1] if u==6 else [0,1,0,0]) for forced in (0,1))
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
        if f[0]=='risk':
            m,h,b,score,w,first,final,ns,nw,ctrl=map(int,f[1:])
            assert w in (0,32,232) and h in (0,1) and b in (0,1)
            if h or w or not b:
                assert first==(0 if h else w or 1488)
            assert final==(first if b else 1488)
            if ctrl:
                full+=1
            else:
                assert m not in claims
                claims[m]=(h,b,score,w,ns,nw)
        if f[0]!='batch':
            continue
        g,d,p,i,pct,align,e,active,path,votes,hits,compact,prev=map(int,f[1:14])
        assert (g,d,p,i)==schedule[len(rows)]
        if p==i==0:
            last=0
            run=0
            prior=(0,[0]*3)
        assert last==prev and path in (0,1)
        last=path
        raw=list(map(float,f[14:]))
        assert len(raw)==len(arms)*reps and min(raw)>0
        t=[median(raw[j:j+reps]) for j in range(0,len(raw),reps)]
        chosen=t[4] if path else t[1]
        best=min(t[4],t[1])
        kind='steady' if i>0 else 'initial' if not p else 'ramp' if g else 'abrupt'
        row=dict(gradual=g,dwell=d,phase=p,age=i,kind=kind,pct=pct/4,aligned=align/4,
                 eligible=e,warps=active,votes=votes,hits=hits,compact=compact,
                 transition='BD'[prev]+'BD'[path],chosen=chosen,oracle=best,
                 selection=chosen-best,**dict(zip(arms,t)))
        dv=votes-old_e if run else 0
        dh=hits-old_h if run else 0
        run=run+1 if path==prev else 1
        old_e,old_h=votes,hits
        after=predict([votes,hits,dv,run,model['lut'][hits*129+votes],dh],path)
        for m,name in enumerate(policies):
            assert claims.pop(m)==(prev,path,prior[0],prior[1][m] if m<3 else 0,after[0],after[1][m] if m<3 else 0)
            row[name+'_width']=prior[1][m] if m<3 else 0
        row['score']=prior[0]
        prior=after
        rows.append(row)
    assert sorted(expected)==sorted(checks) and not claims and full==18*len(policies)
    assert len(rows)==len(schedule)==1872
    print('PASS',len(checks),'rollback controls',controls,len(rows),'paired batches')
    return rows


def summarize(rows):
    summary=[]
    for k in ['all','ramp','BD','BB','DB','DD','BD_real','BB_real','abrupt','steady','initial',2,4,8,16,32,64]:
        group=[r for r in rows if k in ('all',r['kind'],r['transition'],r['dwell'])
               or (k==r['transition']+'_real' and (r['phase'],r['age'])!=(0,0))]
        if not group:
            continue
        def avg(key):
            return mean(r[key] for r in group)
        for name in ['Serial','Lagged']+policies:
            t=avg(name)
            delta=[r[name]-r['Lagged'] for r in group]
            summary.append(dict(group=k,arm=name,n=len(group),mean_us=t,Mps=65536/t,
                vs_serial_us=t-avg('Serial'),vs_reference_us=t-avg(ref),vs_lagged_us=mean(delta),
                median_vs_lagged_us=median(delta),wins_vs_lagged=sum(x<0 for x in delta),
                selection_us=avg('selection'),total_us=t-avg('oracle'),
                dispatch_us=t-avg('chosen'),
                w32=sum(r.get(name+'_width')==32 for r in group),
                w232=sum(r.get(name+'_width')==232 for r in group),
                true_flags=sum(bool(r.get(name+'_width')) and r['transition']=='BD' for r in group),
                false_flags=sum(bool(r.get(name+'_width')) and r['transition']=='BB' for r in group)))
    return summary


rows=audit()
if ablation:
    primary=list(csv.DictReader(open(base/'batches.csv')))
    assert len(primary)==len(rows)
    for a,b in zip(primary,rows):
        for k in list(a)[:13]+['score','Risk32_width','Risk232_width','Adaptive_width']:
            assert a[k]==str(b[k])
save('batches',rows)
summary=summarize(rows)
assert summary[2+len(policies)]['n']==144
save('summary',summary)

# Decompose paired end-to-end differences, including the common risk path.
parts=[]
for k in ('all','ramp'):
    subset=[r for r in rows if k=='all' or r['kind']==k]
    for name in policies:
        for signal in ('correct','false','no_flag'):
            def category(r):
                if not r[name+'_width']:
                    return 'no_flag'
                return 'correct' if r['transition']=='BD' else 'false'
            sub=[r for r in subset if category(r)==signal]
            if not sub:
                continue
            delta=[r[name]-r[ref] for r in sub]
            parts.append(dict(group=k,arm=name,signal=signal,n=len(sub),
                              reference=ref,vs_reference_us=mean(delta),net_ms=sum(delta)/1000,
                              contribution_us=sum(delta)/len(subset)))
save('effects',parts)
