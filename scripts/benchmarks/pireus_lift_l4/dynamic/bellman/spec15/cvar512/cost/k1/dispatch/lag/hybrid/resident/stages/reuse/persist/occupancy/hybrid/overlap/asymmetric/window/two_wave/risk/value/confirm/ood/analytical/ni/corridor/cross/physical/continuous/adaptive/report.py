"""Recheck all selections and compute paired whole-sequence bootstrap intervals."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import gzip
import numpy as np
from fit import predict, features, split, train

if not __debug__:
    raise RuntimeError('Enable assertions')

src=Path(__file__).resolve().parent
q=Path('../../../../..')
arms=['W0','W232','Flow','Adaptive']
names=arms+['device','prediction']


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
    for name in ('Adaptive.ptx','tree.hpp'):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==manifest('build')[name]
    def seeds(file):
        with file.open() as f:
            return [int(r['seed']) for r in csv.DictReader(f)]
    ids=seeds(Path('seeds.csv'))
    assert ids==sorted(set(ids)) and len(ids)==13410
    assert not set(ids).intersection(seeds(q/'seeds.csv')+seeds(q/'corridor/seeds.csv'))
    assert all(458752<=(s-7471104)%1048576<459776 for s in ids)
    tree=split(train(q))
    assert str(tree)==Path('tree.txt').read_text().strip()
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
    count=ramps=0
    for block in range(4):
        lines=read(f'adaptive-{block}.log')
        assert lines[-1]=='PASS'
        pending=Counter((n,u,f,k) for n,k in [(21835,357),(len(ids),252)]
                        for u in range(4) for f in (-1,0,1))
        stream=iter(lines)
        audits=[]
        selected={}
        for line in stream:
            tag,*fields=line.split()
            if tag=='fresh':
                assert fields==['13410','eligible=322','rollback=252']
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
            if tag=='case':
                s,t,path,nv,nh,p=map(int,fields)
                route,votes,hits,ramp,ppm=selected.pop(t)
                assert (seq,route,votes,hits,ppm)==(s,path,nv,nh,p)
                assert len(audits)==4
                for u,(r,w,c) in enumerate(audits):
                    assert r==path and w==(232 if u==1 or (u==3 and p>217200) else c)
                audits.clear()
                row=dict(sequence=s,tick=t,route=path,ramp=ramp,ppm=p)
                for name in names:
                    label,*vals=next(stream).split()
                    times=np.asarray(vals,float)
                    assert label=='times' and len(times)==8 and np.isfinite(times).all() and min(times)>0
                    row[name]=np.median(times)
                assert row['device']<=row['prediction']<=row['Adaptive']
                data.append(row)
        assert not any(pending.values()) and not selected and not audits
    assert sorted(members)==list(range(len(ids))) and len(seen)==192 and not hashes
    assert count==22016 and ramps==4800
    return data


def estimate(data):
    rng=np.random.default_rng(47145)
    weights=np.ones((20001,192))
    for family in range(6):
        weights[1:,np.arange(192)%48//8==family]=rng.multinomial(32,[1/32]*32,size=20000)
    rows=[]
    calibration=[]
    for scope in ['all','ramp','BB','BD']:
        subset=[r for r in data if scope=='all' or (scope=='ramp' and r['ramp'])
                or scope==('BD' if r['route'] else 'BB')]
        a=np.array([[r[k] for k in names] for r in subset])
        use=np.array([r['ppm']>217200 for r in subset])
        route=np.array([r['route'] for r in subset])
        print(scope,len(route),'W232/BD',use.sum(),route[use].sum(),'Flow/BD',sum(~use),route[~use].sum())
        pred=np.array([r['ppm']/1e6 for r in subset])
        for label,ix in [('W232',use),('Flow',~use)]:
            calibration.append(dict(scope=scope,choice=label,n=sum(ix),switches=route[ix].sum(),
                                    mean_prediction=pred[ix].mean(),observed=route[ix].mean()))
        sums=np.zeros((192,9))
        np.add.at(sums,[r['sequence'] for r in subset],
                  np.column_stack((np.ones(len(a)),a,a[:,:3].min(1),np.where(use,a[:,1],a[:,2]))))
        draws=weights@sums
        assert min(draws[:,0])>0
        means=draws[:,1:]/draws[:,:1]
        def add(metric,arm,x):
            lo,hi=np.percentile(x[1:],[2.5,97.5])
            rows.append(dict(scope=scope,metric=metric,arm=arm,estimate=round(x[0],4),
                             lo=round(lo,4),hi=round(hi,4)))
        for i,arm in enumerate(arms):
            add('latency_us',arm,means[:,i])
            add('Mps',arm,65536/means[:,i])
            add('regret_us',arm,means[:,i]-means[:,6])
            if i<3:
                add('Adaptive_minus_us',arm,means[:,3]-means[:,i])
                add('Adaptive_minus_Mps',arm,65536/means[:,3]-65536/means[:,i])
        for key,x in [('device',means[:,4]),('prediction',means[:,5]),
                      ('readback_and_branch',means[:,5]-means[:,4]),
                      ('matched_fixed_mix',means[:,7]),('matched_minus_W232',means[:,7]-means[:,1]),
                      ('Adaptive_minus_matched',means[:,3]-means[:,7])]:
            add(key+'_us','Adaptive',x)
    # Exploratory paired diagnostic for an identical chosen worker.
    matches=[]
    for name in ('W232','Flow'):
        for path in (0,1):
            subset=[r for r in data if (r['ppm']>217200)==(name=='W232') and r['route']==path]
            sums=np.zeros((192,3))
            for r in subset:
                sums[r['sequence']]+=[1,r[name],r['Adaptive']]
            draws=weights@sums
            assert min(draws[:,0])>0
            delta=(draws[:,2]-draws[:,1])/draws[:,0]
            lo,hi=np.percentile(delta[1:],[2.5,97.5])
            matches.append(dict(choice=name,route=path,n=len(subset),fixed=draws[0,1]/len(subset),
                                adaptive=draws[0,2]/len(subset),delta=delta[0],lo=lo,hi=hi))
    save('matched.csv',matches)
    save('effects.csv',rows)
    save('choices.csv',calibration)


if __name__=='__main__':
    records=check()
    save('observations.csv',records)
    estimate(records)
    print('PASS',len(records))
