"""Recheck all selections and compute paired whole-sequence bootstrap intervals."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import gzip
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent.parent))
from fit import predict, features, split, train

if not __debug__:
    raise RuntimeError('Enable assertions')

src=Path(__file__).resolve().parent
q=Path('../../../../../../..')
arms=['Flow','Placebo','Event','Sync','Priority','Reserved']
names=arms+['predP']


def save(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def manifest(name):
    return {n:h for h,n in map(str.split,Path(name+'.sha').read_text().splitlines())}


def check():
    for name,digest in manifest('protocol').items():
        assert hashlib.sha256((src/name).read_bytes()).hexdigest()==digest
    log=Path('job.log').read_text().splitlines()
    assert log[-1]=='PASS' and 'NVIDIA L4' in log[2]
    old=manifest('../tested')
    for name,digest in manifest('tested').items():
        assert log.count(name+': OK')==2
        if name!='fresh':
            assert digest==(old[name] if name in old else manifest('build')[name])
    assert manifest('build')['factor.cpp']==manifest('../build')['factor.cpp']
    assert manifest('build')['tree.hpp']==manifest('../build')['tree.hpp']
    assert {n:h for n,h in old.items() if n not in ('factor','fresh')}=={
        n:h for n,h in manifest('tested').items() if n not in ('six','fresh')}
    def seeds(file):
        with file.open() as f:
            return [int(r['seed']) for r in csv.DictReader(f)]
    ids=seeds(Path('seeds.csv'))
    assert ids==sorted(set(ids)) and len(ids)<21835
    assert not set(ids).intersection(seeds(Path('../seeds.csv'))+seeds(Path('../../seeds.csv'))+seeds(q/'seeds.csv')+seeds(q/'corridor/seeds.csv'))
    assert all(786432<=(s-7471104)%1048576<787456 for s in ids)
    tree=split(train(q))
    assert str(tree)==Path('../../tree.txt').read_text().strip()
    hashes=manifest('logs')
    def read(name):
        raw=gzip.decompress(Path(name+'.gz').read_bytes())
        assert hashlib.sha256(raw).hexdigest()==hashes.pop(name)
        return raw.decode().splitlines()
    print('telemetry medians',np.median([list(map(float,r.split(',')[1:])) for r in read('sensors.csv')],0))
    template={}
    with (q/'batches.csv').open() as f:
        for row in csv.DictReader(f):
            template.setdefault(int(row['sequence']),[]).append(int(row['ramp']))
    members=[]
    seen=set()
    data=[]
    stamps=[]
    count=ramps=0
    cohort=None
    for block in range(4):
        lines=read(f'six-{block}.log')
        assert lines[-1]=='PASS'
        fresh,=[r for r in lines if r.startswith('fresh ')]
        if cohort is None:
            cohort=fresh
            print(cohort)
        assert cohort==fresh and int(fresh.split()[1])==len(ids)
        roll=int(fresh.split('rollback=')[1])
        assert roll>0
        assert lines.count('capacity 8 5 12288')==3
        priority,=[r for r in lines if r.startswith('priority ')]
        low,high,actual=map(int,priority.split()[1:])
        assert actual==high<0 and low>=0
        pending=Counter((n,u,f,k) for n,k in [(21835,357),(len(ids),roll)]
                        for u in range(6) for f in (-1,0,1))
        stream=iter(lines)
        audits=[]
        selected={}
        for line in stream:
            tag,*fields=line.split()
            if tag=='rollback':
                pending[tuple(map(int,fields))]-=1
            if tag=='sequence':
                seq,hot,cold,*indexes=map(int,fields)
                assert seq//48==block and seq not in seen and hot+cold==len(indexes)
                assert not selected and not audits
                seen.add(seq)
                members.extend(indexes)
                last,v,h,age,pv,ph=-1,0,0,0,0,0
                tick=0
            if tag=='trace':
                s,t,path,nv,nh,value,distance,ramp=map(int,fields)
                assert (seq,tick)==(s,t) and template[s][t]==ramp
                if last==0 and value==232 and distance==0:
                    selected[t]=(path,nv,nh,ramp,predict(tree,features(v,h,age,pv,ph)))
                last,v,h,age,pv,ph=path,nv,nh,age+1 if path==last else 1,v,h
                count+=1
                ramps+=ramp
                tick+=1
            if tag=='audit':
                u,route,wave,cursor=map(int,fields)
                assert u==len(audits) and (route or cursor==1488)
                audits.append((route,wave,cursor))
            if tag=='stamp':
                s,t,u=map(int,fields[:3])
                assert s==seq and selected[t][0]==1 and 0<=u<6
                start,pre,post,*a=map(int,fields[4:])
                assert start<=pre<=post and len(a)==12
                active,first,last=a[:3]
                assert active==464
                n=a[3]+a[6]+a[9]
                assert n<=active
                cancels=[(a[i+1],a[i+2]) for i in (3,6,9) if a[i]]
                stamps.append(dict(sequence=s,tick=t,arm=arms[u],profile=float(fields[3]),
                    probe_start=(start-first)/1000,probe_duration=(pre-start)/1000,
                    release=(pre-first)/1000,release_window=(post-pre)/1000,
                    cta_span=(last-first)/1000,active=active,gate=a[3],sample7=a[6],sample15=a[9],
                    cancelled=n,first_cancel=(min(x[0] for x in cancels)-first)/1000 if n else np.nan,
                    last_cancel=(max(x[1] for x in cancels)-first)/1000 if n else np.nan,
                    lag=(max(x[1] for x in cancels)-pre)/1000 if n else np.nan))
            if tag=='case':
                s,t,path,nv,nh,p=map(int,fields)
                route,votes,hits,ramp,ppm=selected.pop(t)
                assert (seq,route,votes,hits,ppm)==(s,path,nv,nh,p)
                assert len(audits)==6
                for u,(r,w,c) in enumerate(audits):
                    assert r==path and w==c
                audits.clear()
                row=dict(sequence=s,tick=t,route=path,ramp=ramp,ppm=p)
                for name in names:
                    label,*vals=next(stream).split()
                    times=np.asarray(vals,float)
                    assert label=='times' and len(times)==12 and np.isfinite(times).all() and min(times)>0
                    row[name]=np.median(times)
                assert row['predP']<row['Placebo']
                data.append(row)
        assert not any(pending.values()) and not selected and not audits
    assert sorted(members)==list(range(len(ids))) and len(seen)==192 and not hashes
    assert count==22016 and ramps==4800
    assert Counter((r['sequence'],r['tick'],r['arm']) for r in stamps)==Counter({
        (r['sequence'],r['tick'],arm):3 for r in data if r['route'] for arm in arms})
    save('stamps.csv',stamps)
    return data,stamps


def analyze(data,stamps):
    from collections import defaultdict
    rng=np.random.default_rng(47527)
    weights=np.ones((20001,192))
    for family in range(6):
        weights[1:,np.arange(192)%48//8==family]=rng.multinomial(32,[1/32]*32,size=20000)
    effects=[]
    stages=[]
    counts=[]
    def add(dest,metric,arm,values,n):
        lo,hi=np.percentile(values[1:],[2.5,97.5])
        dest.append(dict(scope=scope,n=n,metric=metric,arm=arm,
                         mean=round(values[0],5),lo=round(lo,5),hi=round(hi,5)))
    by_key=defaultdict(list)
    for r in stamps:
        by_key[r['sequence'],r['tick'],r['arm']].append(r)
    for scope in ('all','ramp','BB','BD','FlowBD','W232BD'):
        def include(r):
            if scope=='all': return True
            if scope=='ramp': return r['ramp']
            if scope=='BB': return not r['route']
            if scope=='BD': return r['route']
            return r['route'] and (r['ppm']>217200)==(scope=='W232BD')
        rows=[r for r in data if include(r)]
        n=len(rows)
        print(scope,n,'sequences',len(set(r['sequence'] for r in rows)))
        def means(a):
            sums=np.zeros((192,a.shape[1]+1))
            np.add.at(sums,[r['sequence'] for r in rows],np.column_stack((np.ones(n),a)))
            draws=weights@sums
            assert draws[:,0].min()>0
            return (draws[:,1:]/draws[:,:1]).T
        m=means(np.array([[r[name] for name in names] for r in rows]))
        for i,arm in enumerate(arms):
            add(effects,'latency_us',arm,m[i],n)
            add(effects,'Mps',arm,65536/m[i],n)
            add(effects,'delta_us',arm,m[i]-m[0],n)
            add(effects,'delta_Mps',arm,65536/m[i]-65536/m[0],n)
            add(effects,'vs_placebo_us',arm,m[i]-m[1],n)
        add(effects,'prediction_us','Placebo',m[6],n)
        # Exploratory comparison of the two highest throughput arms.
        add(effects,'priority_minus_sync_us','Priority',m[4]-m[3],n)
        add(effects,'priority_minus_sync_Mps','Priority',65536/m[4]-65536/m[3],n)
        add(effects,'sync_minus_event_us','Sync',m[3]-m[2],n)
        if not scope.endswith('BD'):
            continue
        for arm in arms:
            c=[t['cancelled'] for r in rows for t in by_key[r['sequence'],r['tick'],arm]]
            counts.append(dict(scope=scope,arm=arm,replays=len(c),full=c.count(464),
                               zero=c.count(0),minimum=min(c),mean=np.mean(c)))
        for field in ['profile','probe_start','probe_duration','release','release_window','cta_span',
                      'gate','sample7','sample15','cancelled','full_pct','no_cancel_pct','first_cancel','last_cancel','lag']:
            vals=[]
            for r in rows:
                per_arm=[]
                for arm in arms:
                    raw=by_key[r['sequence'],r['tick'],arm]
                    if field=='full_pct':
                        per_arm.append(100*sum(t['cancelled']==464 for t in raw)/3)
                    elif field=='no_cancel_pct':
                        per_arm.append(100*sum(t['cancelled']==0 for t in raw)/3)
                    else:
                        x=[t[field] for t in raw if np.isfinite(t[field])]
                        per_arm.append(np.median(x) if x else np.nan)
                vals.append(per_arm)
            a=np.array(vals)
            if np.isfinite(a).all():
                sm=means(a)
                for i,arm in enumerate(arms):
                    add(stages,field,arm,sm[i],n)
                for i in range(1,6):
                    add(stages,field,arms[i]+'-minus-Flow',sm[i]-sm[0],n)
                if field=='release':
                    for i,arm in enumerate(arms):
                        add(stages,'vs_41_us',arm,sm[i]-41,n)
                    add(stages,field,'Sync-minus-Event',sm[3]-sm[2],n)
            else:
                # No timestamp exists when every replay finished without cancellation.
                # Keep the conditional denominator visible and avoid unpaired differences.
                for i,arm in enumerate(arms):
                    ok=np.isfinite(a[:,i])
                    count=np.bincount([r['sequence'] for r in rows],weights=ok,minlength=192)
                    total=np.bincount([r['sequence'] for r in rows],weights=np.nan_to_num(a[:,i]),minlength=192)
                    den=weights@count
                    if den.min()>0:
                        add(stages,field,arm,(weights@total)/den,ok.sum())
    save('cancellations.csv',counts)
    save('effects.csv',effects)
    save('stages.csv',stages)


if __name__=='__main__':
    data,stamps=check()
    save('observations.csv',data)
    analyze(data,stamps)
    print('PASS',len(data),'batches',len(stamps),'profiles')
