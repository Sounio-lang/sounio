"""Audit the paired L4 replay and test the two frozen noninferiority gates."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

src = Path(__file__).resolve().parent
parent = Path.cwd().parents[1]
sys.path[:0] = [str(src.parents[2])]
from schedule import make, families

def save(path, rows):
    with open(path, 'w') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def verify(root, line):
    digest, name = line.split()
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest

def audit():
    for line in Path('protocol.sha').read_text().splitlines():
        verify(src, line)
    for line in Path('freeze.sha').read_text().splitlines():
        if line.endswith(('ni.sha','Corridor.ptx')):
            verify(Path.cwd(), line)
    manifest = Path('tested.sha').read_text()
    assert manifest.startswith(Path('ni.sha').read_text())
    for line in (parent/'ni/ni.sha').read_text().splitlines():
        if line.split()[1] != 'ni':
            assert line in manifest.splitlines()
    for line in (parent/'frozen.sha').read_text().splitlines():
        if line.split()[1] in ('policy','model.json','distance.hpp','score.hpp'):
            verify(parent, line)
    log = Path('ni.log').read_text().splitlines()
    assert log[-1] == 'PASS'
    assert all(line.split()[1]+': OK' in log for line in manifest.splitlines())
    fresh, = [l.split() for l in log if l.startswith('fresh ')]
    n, hot, roll = int(fresh[1]), int(fresh[2].split('=')[1]), int(fresh[3].split('=')[1])
    assert n < 21835 and hot >= 192 and roll > 0
    with open('seeds.csv') as f:
        ids = [int(r['seed']) for r in csv.DictReader(f)]
    assert len(ids) == n and ids == sorted(set(ids))
    assert {(s-7471104)//1048576 for s in ids} == set(range(1160,1480))
    assert all(131072 <= (s-7471104)%1048576 < 132096 for s in ids)
    with (parent/'geopanel.csv').open() as f:
        assert set(ids).isdisjoint(int(r['seed']) for r in csv.DictReader(f))
    with (parent/'ni/seeds.csv').open() as f:
        assert set(ids).isdisjoint(int(r['seed']) for r in csv.DictReader(f))
    model = json.loads((parent/'model.json').read_text())
    dist = list(map(int,(parent/'distance.hpp').read_text().split('{')[1].split('}')[0].split(',')))
    schedule = ''.join(' '.join(map(str,(i,*row)))+'\n' for i in range(192) for row in make(i%48))
    assert hashlib.sha256(schedule.encode()).hexdigest()+'  schedule.txt' in manifest
    controls, observed = Counter(), Counter()
    for count, k in [(21835,357),(n,roll)]:
        for arm in range(10):
            controls[0,-1,count,arm,250,k] += 1
            if arm not in (1,3):
                for guess in [0,1,0,0,0,0,0]:
                    for force in (0,1):
                        controls[guess,force,count,arm,250,k] += 1
    seen, used, members, rows = set(), set(), [], []
    plan, claims = [], {}
    full = recorded = 0
    for line in log:
        f = line.split()
        if f[0] == 'rollback':
            guess,force,count,arm,steps,route,k = map(int,f[1:])
            observed[guess,force,count,arm,steps,k] += 1
        if f[0] == 'sequence':
            assert not claims and len(plan)==len(rows)
            seq,h,c,*indices = map(int,f[1:])
            assert seq not in seen and 0 <= seq < 192
            assert min(h,c)>0 and h+c==len(indices)==len(set(indices))
            assert min(indices)>=0 and max(indices)<n and used.isdisjoint(indices)
            seen.add(seq)
            used.update(indices)
            members.extend(dict(sequence=seq,seed=ids[j],eligible=int(i<h)) for i,j in enumerate(indices))
            plan.extend(make(seq%48))
        if f[0] == 'risk':
            mode,prev,path,score,width,first,last,ns,nw,ctrl = map(int,f[1:])
            assert mode in (2,3,4,5) and path in (0,1)
            if prev or width or not path:
                assert first==(0 if prev else width or 1488)
            assert last==(first if path else 1488)
            if ctrl:
                full += 1
            else:
                assert mode not in claims
                claims[mode]=(prev,path,score,width,ns,nw)
        if f[0]=='replay':
            mode,prev,path,score,width,ctrl=map(int,f[1:])
            assert mode in (2,3,4,5)
            if ctrl:
                recorded += 1
            else:
                assert -mode not in claims
                claims[-mode]=(prev,path,score,width)
        if f[0] != 'batch':
            continue
        span,dwell,phase,age,pct,align,e,active,path,votes,hits,compact,prev = map(int,f[1:14])
        assert (span,dwell,phase,age,pct,align)==plan[len(rows)]
        assert e==(65536*pct+5000)//10000 and 0<=votes<=128 and 0<=hits<=4
        if age==phase==0:
            last_path=run=old_v=old_h=0
            prior={m:(0,0) for m in (5,2,3,4)}
        assert last_path==prev
        dv,dh=(votes-old_v,hits-old_h) if run else (0,0)
        run=run+1 if path==prev else 1
        old_v,old_h,last_path=votes,hits,path
        j=hits*129+votes
        after={m:(0,0) for m in (5,2,3,4)}
        if not path:
            x=[votes,hits,dv,run,model['lut'][j],dh]
            t=model['tree']
            while 'j' in t:
                t=t['left' if x[t['j']]<=t['x'] else 'right']
            gain=max(min(t['mean_us'][i],t['mean_us'][i+5]) for i in range(5))
            after[5]=(round(max(0,gain-10)*1000),232 if t['action']==232 else 0)
            after[2]=(dist[j],232 if dist[j]<=2048 else 0)
            band=hits==4 and 91<=votes<=97
            after[3]=(0,232 if band else 0)
            after[4]=(dist[j],max(after[2][1],after[3][1]))
        for m in (5,2,3,4):
            assert claims.pop(-m)==(prev,path,*prior[m])
            assert claims.pop(m)==(prev,path,*prior[m],*after[m])
        raw=list(map(float,f[14:]))
        assert len(raw)==100 and min(raw)>0 and np.isfinite(raw).all()
        v,b,d,z,c,u,rv,rd,rc,ru=[median(raw[i:i+10]) for i in range(0,100,10)]
        rows.append(dict(sequence=seq,family=list(families)[seq%48//8],span=span,
                         phase=phase,age=age,ramp=int(span>0 and age<=0),votes=votes,hits=hits,
                         path=path,Value_width=prior[5][1],Distance_width=prior[2][1],
                         Corridor_width=prior[3][1],Union_width=prior[4][1],
                         Value=v,Distance=d,Corridor=c,Union=u,B=b,D=z,oracle=min(b,z),
                         replay_Value=rv,replay_Distance=rd,replay_Corridor=rc,replay_Union=ru))
        prior=after
    assert observed==controls and full==recorded==120 and not claims
    assert len(seen)==192 and len(used)==n and sum(m['eligible'] for m in members)==hot
    assert len(plan)==len(rows)==22016 and sum(r['ramp'] for r in rows)==4800
    print('PASS',len(rows),'batches',len(members),'records',hot,'hot',sum(observed.values()),
          'controls',roll,'new and 357 legacy rollbacks')
    save('members.csv',members)
    save('batches.csv',rows)
    return rows


def analyze(rows):
    seq=np.array([r['sequence'] for r in rows])
    def col(name):
        return np.array([r[name] for r in rows])
    ramps=col('ramp')==1
    assert len(set(seq[ramps]))==160
    rng=np.random.default_rng(44138192)
    w=np.ones((20001,192))
    for i in range(6):
        w[1:,np.arange(192)%48//8==i]=rng.multinomial(32,[1/32]*32,size=20000)
    def sums(data):
        return w@np.bincount(seq,weights=data,minlength=192)
    n=sums(np.ones(len(seq)))
    m=sums(ramps)
    assert min(m)>0
    summary=[]
    def add(name,metric,x,gate=''):
        lo,hi=np.quantile(x[1:],[.025,.975])
        result=''
        if gate=='throughput':
            result=bool(lo>-.5)
        if gate=='ramp':
            result=bool(hi<5)
        summary.append(dict(policy=name,metric=metric,estimate=x[0],lower=lo,upper=hi,passed=result))
        return result
    gates=[]
    actions=[]
    for name in ('Value','Distance','Corridor','Union'):
        width=col(name+'_width')
        equal=width==col('Value_width')
        actions.append(dict(policy=name,all=int(sum(width>0)),ramp=int(sum(ramps&(width>0))),
                            matched_ramps=int(sum(ramps&equal))))
        for prefix in ('','replay_'):
            arm=prefix+name
            t=col(arm)
            ref=col(prefix+'Value')
            primary=arm=='Union'
            add(arm,'Mps',65536*n/sums(t))
            add(arm,'ramp_us',sums((t-col('oracle'))*ramps)/m)
            if name!='Value':
                gates.append(add(arm,'change_pct',100*(sums(ref)/sums(t)-1),'throughput' if primary else ''))
                gates.append(add(arm,'excess_us',sums((t-ref)*ramps)/m,'ramp' if primary else ''))
                add(arm,'equal_contribution_us',sums((t-ref)*ramps*equal)/m)
                add(arm,'unequal_contribution_us',sums((t-ref)*ramps*~equal)/m)
        gap=col(name)-col('replay_'+name)
        add(name,'online_minus_replay_us',sums(gap)/n)
        add(name,'online_minus_replay_ramp_us',sums(gap*ramps)/m)
        if name!='Value':
            gap=gap-(col('Value')-col('replay_Value'))
            add(name,'difference_of_excess_us',sums(gap*ramps)/m)
            add(name,'matched_difference_us',sums(gap*ramps*equal)/m)
    # Exploratory incremental value, outside both primary gates.
    for prefix in ('','replay_'):
        arm=prefix+'Union'
        u,d=col(arm),col(prefix+'Distance')
        add(arm,'vs_distance_pct',100*(sums(d)/sums(u)-1))
        add(arm,'vs_distance_ramp_us',sums((u-d)*ramps)/m)
    save('summary.csv',summary)
    save('actions.csv',actions)
    tests=[x for x in gates if x!='']
    assert len(tests)==2
    print('Joint noninferiority',all(tests))

if __name__=='__main__':
    analyze(audit())
