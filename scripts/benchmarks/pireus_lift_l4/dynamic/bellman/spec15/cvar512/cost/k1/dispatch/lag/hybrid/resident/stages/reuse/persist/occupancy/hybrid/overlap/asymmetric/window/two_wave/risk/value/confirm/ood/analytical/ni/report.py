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
parent = Path.cwd().parent
sys.path[:0] = [str(src.parent), str(src.parents[1])]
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
        if line.endswith('ni.sha'):
            verify(Path.cwd(), line)
    manifest = Path('tested.sha').read_text()
    assert manifest.startswith(Path('ni.sha').read_text())
    for line in (parent/'geo.sha').read_text().splitlines():
        if line.split()[1] not in ('geo', 'schedule.txt'):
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
    assert all(65536 <= (s-7471104)%1048576 < 66560 for s in ids)
    with (parent/'geopanel.csv').open() as f:
        assert set(ids).isdisjoint(int(r['seed']) for r in csv.DictReader(f))
    model = json.loads((parent/'model.json').read_text())
    dist = list(map(int,(parent/'distance.hpp').read_text().split('{')[1].split('}')[0].split(',')))
    schedule = ''.join(' '.join(map(str,(i,*row)))+'\n' for i in range(192) for row in make(i%48))
    assert hashlib.sha256(schedule.encode()).hexdigest()+'  schedule.txt' in manifest
    controls, observed = Counter(), Counter()
    for count, k in [(21835,357),(n,roll)]:
        for arm in range(4):
            controls[0,-1,count,arm,250,k] += 1
            if arm in (0,2):
                for guess in [0,1,0,0,0,0,0]:
                    for force in (0,1):
                        controls[guess,force,count,arm,250,k] += 1
    seen, used, members, rows = set(), set(), [], []
    plan, claims = [], {}
    full = 0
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
            assert mode in (2,5) and path in (0,1)
            if prev or width or not path:
                assert first==(0 if prev else width or 1488)
            assert last==(first if path else 1488)
            if ctrl:
                full += 1
            else:
                assert mode not in claims
                claims[mode]=(prev,path,score,width,ns,nw)
        if f[0] != 'batch':
            continue
        span,dwell,phase,age,pct,align,e,active,path,votes,hits,compact,prev = map(int,f[1:14])
        assert (span,dwell,phase,age,pct,align)==plan[len(rows)]
        assert e==(65536*pct+5000)//10000 and 0<=votes<=128 and 0<=hits<=4
        if age==phase==0:
            last_path=run=old_v=old_h=0
            prior={5:(0,0),2:(0,0)}
        assert last_path==prev
        dv,dh=(votes-old_v,hits-old_h) if run else (0,0)
        run=run+1 if path==prev else 1
        old_v,old_h,last_path=votes,hits,path
        j=hits*129+votes
        after={5:(0,0),2:(0,0)}
        if not path:
            x=[votes,hits,dv,run,model['lut'][j],dh]
            t=model['tree']
            while 'j' in t:
                t=t['left' if x[t['j']]<=t['x'] else 'right']
            gain=max(min(t['mean_us'][i],t['mean_us'][i+5]) for i in range(5))
            after[5]=(round(max(0,gain-10)*1000),232 if t['action']==232 else 0)
            after[2]=(dist[j],232 if dist[j]<=2048 else 0)
        for m in (5,2):
            assert claims.pop(m)==(prev,path,*prior[m],*after[m])
        raw=list(map(float,f[14:]))
        assert len(raw)==32 and min(raw)>0 and np.isfinite(raw).all()
        v,b,d,z=[median(raw[i:i+8]) for i in range(0,32,8)]
        rows.append(dict(sequence=seq,family=list(families)[seq%48//8],span=span,
                         phase=phase,age=age,ramp=int(span>0 and age<=0),votes=votes,hits=hits,
                         path=path,Value_width=prior[5][1],Distance_width=prior[2][1],
                         Value=v,Distance=d,B=b,D=z,oracle=min(b,z)))
        prior=after
    assert observed==controls and full==60 and not claims
    assert len(seen)==192 and len(used)==n and sum(m['eligible'] for m in members)==hot
    assert len(plan)==len(rows)==22016 and sum(r['ramp'] for r in rows)==4800
    print('PASS',len(rows),'batches',len(members),'records',hot,'hot',sum(observed.values()),
          'controls',roll,'new and 357 legacy rollbacks')
    save('members.csv',members)
    save('batches.csv',rows)
    return rows

def analyze(rows):
    sums = np.zeros((192,7))
    for r in rows:
        v,d,o,m = r['Value'],r['Distance'],r['oracle'],r['ramp']
        sums[r['sequence']] += (1,v,d,m,m*(v-o),m*(d-o),m*(d-v))
    assert (sums[:,3]>0).sum()==160
    keys=['n','value_us','distance_us','ramps','value_regret','distance_regret','excess']
    save('sequences.csv',[dict(sequence=i,family=list(families)[i%48//8],**dict(zip(keys,x)))
                          for i,x in enumerate(sums)])
    rng=np.random.default_rng(44138192)
    samples=np.zeros((20001,7))
    samples[0]=sums.sum(axis=0)
    for i in range(6):
        group=sums[np.arange(192)%48//8==i]
        assert len(group)==32
        samples[1:]+=rng.multinomial(32,[1/32]*32,size=20000) @ group
    n,v,d,m,rv,rd,delta=samples.T
    assert np.allclose(delta,rd-rv) and min(m)>0
    metrics={'throughput_change_pct':100*(v/d-1),'ramp_excess_us':delta/m,
             'saved_us':(v-d)/n,'Value_Mps':65536*n/v,'Distance_Mps':65536*n/d,
             'Value_ramp_us':rv/m,'Distance_ramp_us':rd/m}
    summary=[]
    for name,arr in metrics.items():
        lo,hi=np.quantile(arr[1:],[.025,.975])
        gate=''
        if name=='throughput_change_pct':
            gate=bool(lo>-.5)
        if name=='ramp_excess_us':
            gate=bool(hi<5)
        summary.append(dict(metric=name,estimate=arr[0],lower=lo,upper=hi,passed=gate))
        print(name,arr[0],lo,hi,gate)
    save('summary.csv',summary)
    print('Joint noninferiority',all(x['passed'] for x in summary[:2]))

if __name__=='__main__':
    analyze(audit())
