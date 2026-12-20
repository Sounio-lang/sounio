"""Reconstruct causal actions, verify disjointness, bootstrap matched whole sequences."""
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
import numpy as np
import sys
from check_geometry import check
sys.path.append(str(Path(__file__).resolve().parent.parent))
from schedule import families,make
distance=check()

arms=['Masked','B','Serial','Lagged','D','Risk232','ValueW232','Distance','Speed','Crossing']
online=['Lagged','Masked']+arms[5:]
modes=['Masked']+arms[5:]
model=json.loads(Path('model.json').read_text())
risk=json.loads(Path('prior.json').read_text())
assert model['lut']==risk['lut']

def save(name,rows):
    with open(name+'.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        for r in rows:
            out.writerow({k:round(float(v),6) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})

def predict(x,b,last_distance):
    if b:
        return [(0,0)]*6
    t=model['tree']
    while 'j' in t:
        t=t['left' if x[t['j']]<=t['x'] else 'right']
    gains=[min(t['mean_us'][i],t['mean_us'][i+5]) for i in range(5)]
    gain=max(gains)
    w=model['widths'][gains.index(gain)]
    s=round(max(0,gain-10)*1000)
    a=[w if gain>threshold else 0 for threshold in (10,20,30)]
    a.append(232 if t['action']==232 else 0)
    assert a[1]==a[2]==a[3] and a[0]==t['action']
    t=risk['tree']
    while 'j' in t:
        t=t['left' if x[t['j']]<=t['x'] else 'right']
    d=distance[129*x[1]+x[0]]
    v=last_distance-d
    # Index by CUDA mode. Time-to-crossing <= one batch.
    return [(s,0),(t['score'],t['widths'][1]),(d,232 if d<=2048 else 0),
            (d,232 if v>=2048 else 0),(d,232 if v>0 and d/v<=1 else 0),(s,a[3])]

def audit():
    p=Path(__file__).resolve().parent
    for line in Path('protocol.sha').read_text().splitlines():
        digest,name=line.split()
        assert sha256((p/name).read_bytes()).hexdigest()==digest
    for line in Path('frozen.sha').read_text().splitlines():
        digest,name=line.split()
        if name!='generateNew':
            assert sha256(Path(name).read_bytes()).hexdigest()==digest
    log=Path('geo.log').read_text().splitlines()
    manifest=Path('tested.sha').read_text()
    assert manifest.startswith(Path('geo.sha').read_text()) and log[-1]=='PASS'
    assert all(line.split()[1]+': OK' in log for line in manifest.splitlines())
    new,=[s.split() for s in log if s.startswith('fresh ')]
    n=int(new[1])
    seeds=[int(r['seed']) for r in csv.DictReader(open('geopanel.csv'))]
    assert seeds==sorted(set(seeds)) and len(seeds)==n
    assert set((s-7471104)//1048576 for s in seeds)==set(range(1560,1640))
    # Verify the original dispatch panel range and all later published cohorts.
    assert all((s-7471104)//1048576 not in range(1532,1548) for s in seeds)
    previous=Path.cwd().parents
    cohorts=['oodpanel','confirmpanel','valuepanel','riskpanel','wavespanel',
             'windowpanel','unseen','newpanel','prospective']
    files=[previous[i]/(name+'.csv') for i,name in enumerate(cohorts)]
    files.extend([previous[2]/'slack/valuepanel.csv',previous[10]/'seeds.csv'])
    for path in files:
        with path.open() as f:
            assert set(seeds).isdisjoint(int(row['seed']) for row in csv.DictReader(f))
    for name in ['model.json','prior.json','score.hpp','schedule.txt']:
        assert Path(name).read_bytes()==(previous[0]/name).read_bytes()
    old=(previous[0]/'tested.sha').read_text().splitlines()
    assert all(line in manifest.splitlines() for line in old if line.endswith('.cubin'))
    controls={21835:357,n:int(new[3].split('=')[1])}
    expected=[]
    for count in controls:
        for u in range(len(arms)):
            expected.append((count,u,0,-1))
            guesses=([0,1]+[0]*5 if u==0 or u>=5 else [0,1] if u==3 else [0] if u==2 else [])
            expected.extend((count,u,g,b) for g in guesses for b in (0,1))
    expected_plan=''.join(' '.join(map(str,(seq,*row)))+'\n' for seq in range(48) for row in make(seq))
    assert expected_plan==Path('schedule.txt').read_text()
    schedule=[]
    checks,rows,claims=[],[],{}
    full=0
    used=set()
    members=[]
    seqs=set()
    for line in log:
        f=line.split()
        if f[0]=='sequence':
            assert len(rows)==len(schedule) and not claims
            seq,hot,cold,*ids=map(int,f[1:])
            assert seq not in seqs and 0<=seq<48 and min(hot,cold)>0
            assert hot+cold==len(ids)==len(set(ids)) and not used.intersection(ids)
            seqs.add(seq)
            used.update(ids)
            members.extend(dict(sequence=seq,seed=seeds[k],eligible=int(i<hot)) for i,k in enumerate(ids))
            schedule.extend(make(seq))
        if f[0]=='rollback':
            guess,force,count,u,steps,route,k=map(int,f[1:])
            assert steps==250 and k==controls[count] and k>0
            checks.append((count,u,guess,force))
        if f[0]=='risk':
            m,h,b,score,w,first,final,ns,nw,ctrl=map(int,f[1:])
            assert w in (0,32,58,116,232,464) and h in (0,1) and b in (0,1)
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
        g,d,phase,i,pct,align,e,active,path,votes,hits,compact,prev=map(int,f[1:14])
        assert (g,d,phase,i,pct,align)==schedule[len(rows)]
        assert e==(65536*pct+5000)//10000
        if phase==i==0:
            last=run=0
            prior=[(0,0)]*6
        assert last==prev and path in (0,1)
        raw=list(map(float,f[14:]))
        assert len(raw)==100 and min(raw)>0
        t=[median(raw[j:j+10]) for j in range(0,100,10)]
        kind='steady' if i>0 else 'initial' if not phase else 'ramp' if g else 'abrupt'
        row=dict(sequence=seq,family=list(families)[seq//8],span=g,density_bp=pct,grouping_bp=align,eligible=e,warps=active,dwell=d,phase=phase,age=i,kind=kind,
                 votes=votes,hits=hits,transition='BD'[prev]+'BD'[path],
                 oracle=min(t[4],t[1]),chosen=t[4] if path else t[1],**dict(zip(arms,t)))
        dv=votes-old_e if run else 0
        dh=hits-old_h if run else 0
        run=run+1 if path==prev else 1
        old_e,old_h,last=votes,hits,path
        after=predict([votes,hits,dv,run,model['lut'][hits*129+votes],dh],path,prior[2][0])
        for m,name in zip((0,1,5,2,3,4),modes):
            assert claims.pop(m)==(prev,path,*prior[m],*after[m])
            row[name+'_width']=prior[m][1]
        row['prev_distance_q16']=prior[2][0]
        prior=after
        rows.append(row)
    assert sorted(expected)==sorted(checks) and not claims and full==180
    assert len(rows)==len(schedule)==5504 and len(seqs)==48 and used==set(range(n))
    assert sum(x['eligible'] for x in members)==int(new[2].split('=')[1])
    assert sum(r['kind']=='ramp' for r in rows)==1200
    print('PASS',len(checks),'rollback controls',controls,len(rows),'paired batches')
    save('members',members)
    return rows

rows=audit()
save('batches',rows)
rng=np.random.default_rng(44041)
weights=np.column_stack([rng.multinomial(8,[1/8]*8,size=20000) for _ in families])
weights=np.vstack((np.ones(48),weights))
assert np.all(weights.reshape(-1,6,8).sum(axis=2)==8)

def ci(a):
    lo,hi=np.quantile(a[1:],[.025,.975])
    return dict(estimate=a[0],lower=lo,upper=hi)

summary,contrasts,groups,actions=[],[],[],[]
subsets={'all':rows}
for kind in ['ramp','steady','abrupt']:
    subsets[kind]=[r for r in rows if r['kind']==kind]
for span in (2,4,8,16):
    subsets['ramp'+str(span)]=[r for r in subsets['ramp'] if r['span']==span]
for family in families:
    for suffix in ['all','ramp']:
        subsets[family+'_'+suffix]=[r for r in subsets[suffix] if r['family']==family]
# Sensitivity, preserving the original resampling within remaining families.
for omitted in families:
    for subset in ("all","ramp"):
        subsets[f"without_{omitted}_{subset}"]=[r for r in subsets[subset] if r["family"]!=omitted]
for group,data in subsets.items():
    if not data: continue
    counts=np.bincount([r['sequence'] for r in data],minlength=48)
    den=weights@counts
    assert min(den)>0
    def means(k):
        sums=np.bincount([r['sequence'] for r in data],weights=[r[k] for r in data],minlength=48)
        return (weights@sums)/den
    oracle=means('oracle')
    ts={name:means(name) for name in online}
    for name,t in ts.items():
        for metric,arr in [('us',t),('Mps',65536/t),('regret_us',t-oracle)]:
            summary.append(dict(group=group,n=len(data),arm=name,metric=metric,**ci(arr)))
        if name in online[3:]:
            for ref in ['ValueW232','Lagged','Masked','Risk232']:
                if name==ref: continue
                for metric,arr in [('saved_us',ts[ref]-t),('gain_Mps',65536/t-65536/ts[ref])]:
                    contrasts.append(dict(group=group,arm=name,ref=ref,metric=metric,**ci(arr)))
        if name not in modes[1:]: continue
        chosen=[r for r in data if r[name+'_width']]
        actions.append(dict(group=group,arm=name,n=len(chosen),
            sequences=len(set(r['sequence'] for r in chosen)),
            BD=sum(r['transition']=='BD' for r in chosen),
            BB=sum(r['transition']=='BB' for r in chosen),
            saved_value_ms=sum(r['ValueW232']-r[name] for r in chosen)/1000,
            saved_masked_ms=sum(r['Masked']-r[name] for r in chosen)/1000,
            saved_lagged_ms=sum(r['Lagged']-r[name] for r in chosen)/1000))
    for i in range(48):
        rs=[r for r in data if r['sequence']==i]
        if not rs: continue
        groups.append(dict(group=group,sequence=i,n=len(rs),**{k:sum(r[k] for r in rs) for k in online+['oracle','chosen']}))
save('summary',summary)
save('paired',contrasts)
save('sequences',groups)
save('actions',actions)
