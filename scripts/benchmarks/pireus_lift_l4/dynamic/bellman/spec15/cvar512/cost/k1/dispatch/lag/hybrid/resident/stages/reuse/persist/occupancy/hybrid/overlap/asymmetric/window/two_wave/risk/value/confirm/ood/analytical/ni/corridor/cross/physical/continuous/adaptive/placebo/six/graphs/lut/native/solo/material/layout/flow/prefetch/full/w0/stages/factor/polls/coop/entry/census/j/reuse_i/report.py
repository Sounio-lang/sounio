"""Full-grid StartD confirmation. Run in the receipt directory."""
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

routes = ['BB','BD','DB','DD','startB','startD','all']
arms = "NRIS"


def load(panel):
    p = Path(str(panel))
    src = p
    job = (p/'jobid').read_text().strip()
    log = gzip.decompress((p/'job.log.gz').read_bytes()).decode().splitlines()
    assert log[0]=='JOB='+job and 'NVIDIA L4' in log[2] and log[-1]=='PASS'
    assert [l for l in log if l.startswith('verified ')]==[f'verified {i}' for i in range(5)]
    assert log.count(f"cohort {panel}")==1
    for i in range(4):
        assert log.count(f'resources {i} 8 128')==1
    ok = {l.split(':')[0] for l in log if l.endswith(': OK')}
    for path in (Path('reuse.sha'),Path('frozen.sha'),src/'panel.sha',src/'data.sha'):
        for line in path.read_text().splitlines():
            assert line.split()[1] in ok
    raw = gzip.decompress((src/'groups.gz').read_bytes())
    assert sha256(raw).hexdigest()+'  groups' in (src/'data.sha').read_text()
    g = np.frombuffer(raw,dtype='<u8').reshape(22018,7)[2:].astype(int)
    seq,tick,r = g[:,:3].T
    counts = np.bincount(seq)
    schedule = seq[tick==0]
    assert np.array_equal(np.sort(schedule),np.arange(192))
    assert len(counts)==192 and counts.sum()==22016
    key = 2*np.where(tick==0,2,np.roll(r,1))+r
    t = np.zeros((192,4,4,2))
    ev = np.zeros((2,len(g),4))
    it = 0
    order = [0,1,3,2]
    for l in log:
        if l.startswith('time '):
            i,n,rep,arm,gpu,wall = map(int,l.split()[1:])
            assert i==schedule[it//16] and rep==it//4%4
            assert arm==(i//4+panel+order[3-it%4 if rep%2 else it%4])%4
            assert n==counts[i] and not t[i,rep,arm,0]
            t[i,rep,arm] = gpu,wall
            it+=1
        if l.startswith('stage '):
            rep,j,a,x,y,z,end = map(int,l.split()[1:])
            assert 2<=j<22018 and 0<=x<=y<=z<end and not ev[rep,j-2,a]
            assert seq[j-2]==i and rep in (0,1) and a==arm
            ev[rep,j-2,a] = end-z
    assert it==192*16 and np.all(t>0) and np.all(ev>0)
    totals = np.zeros((192,len(routes),5))
    np.add.at(totals,(seq,key),np.column_stack([np.ones(len(g)),ev.mean(0)/1000]))
    totals[:,-1] = totals[:,:-1].sum(1)
    return job,totals,t[:,2:].mean(1)/1000


def save(name,rows):
    with open(name+'.csv','w') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)


def bootstrap(source):
    rng = np.random.default_rng(56800)
    draws = rng.integers(0,5,(50000,5))
    sums = np.empty((50001,source.shape[1]))
    sums[0] = source.sum(0)
    for start in range(0,50000,500):
        idx = np.empty((500,5,192),int)
        for family in range(6):
            keys = np.flatnonzero(np.arange(192)%48//8==family)
            idx[:,:,keys] = rng.choice(keys,(500,5,32))
        idx += 192*draws[start:start+500,:,None] + 960*np.arange(500)[:,None,None]
        weights = np.bincount(idx.ravel(),minlength=500*960).reshape(500,960)
        sums[start+1:start+501] = weights@source
    return sums


def ci(x):
    return list(np.round([x[0],*np.percentile(x[1:],[2.5,97.5])],6))


def report():
    jobs = [['job','panel','arm','DD_us','DB_us','wall_Mps']]
    source = []
    seen = set()
    for old in Path('../../../../../../../..').glob('[0-4]/seeds.csv'):
        seen.update(int(row['seed']) for row in csv.DictReader(old.open()))
    assert len(seen)==67601
    for p in range(5):
        ids = [int(row['seed']) for row in csv.DictReader(open(f'{p}/seeds.csv'))]
        assert ids == sorted(set(ids)) and seen.isdisjoint(ids)
        assert all(0 <= (i-7471104)%1048576-1026048-4096*p < 1024 for i in ids)
        seen.update(ids)
        oracle = gzip.decompress(Path(f'{p}/oracle.log.gz').read_bytes())
        assert sha256(oracle).hexdigest()+'  oracle.log' in Path(f'{p}/data.sha').read_text()
        assert f'fresh {len(ids)} eligible=' in oracle.decode()
    for panel in range(5):
        job,totals,chain = load(panel)
        source.append(np.column_stack([totals.reshape(192,-1),chain.reshape(192,-1)]))
        t = totals.sum(0)
        for i,name in enumerate(arms):
            jobs.append([job,panel,name,
                         *np.round([t[3,i+1]/t[3,0],t[2,i+1]/t[2,0],
                                    65536*t[-1,0]/chain[:,i,1].sum()],6)])
    assert len(set(row[0] for row in jobs[1:]))==5
    save('jobs',jobs)
    sums = bootstrap(np.vstack(source))
    groups = sums[:,:-8].reshape(50001,len(routes),5)
    chain = sums[:,-8:].reshape(50001,4,2)/groups[:,[-1],0,None]
    results = [['metric','batches','arm','estimate','lo','hi']]
    changes = [['metric','contrast','estimate','lo','hi']]
    def record(metric,count,x,sign):
        for i,name in enumerate(arms):
            results.append([metric,int(count),name,*ci(x[:,i])])
        for pair in ('IN','RN','SN','RI','SI','SR'):
            j,k = map(arms.index,pair)
            delta = sign*(x[:,j]-x[:,k])
            contrast = '_'.join(pair)
            changes.append([metric,contrast,*ci(delta)])
            if metric.endswith('_Mps'):
                changes.append([metric[:-3]+'pct',contrast,*ci(100*delta/x[:,k])])

    for i,label in enumerate(routes):
        count = groups[:,i,0]
        assert np.all(count>0)
        record(label+'_us',count[0],groups[:,i,1:5]/count[:,None],-1)
    for i,name in enumerate(['gpu','wall']):
        us = chain[:,:,i]
        record(name+'_us',groups[0,-1,0],us,-1)
        record(name+'_Mps',groups[0,-1,0],65536/us,1)

    db,dd = (groups[:,i,1:5]/groups[:,i,:1] for i in [2,3])
    gain = db[:,0]-db[:,2]
    penalty = dd[:,2]-dd[:,0]
    for i in (1,3):
        tag = arms[i]+'_I'
        if np.all(gain>0):
            changes.append(['DB_retained_pct',tag,*ci(100*(db[:,0]-db[:,i])/gain)])
        if np.all(penalty>0):
            changes.append(['DD_recovered_pct',tag,*ci(100*(dd[:,2]-dd[:,i])/penalty)])
    save('rates',results)
    save('contrasts',changes)


if __name__=='__main__':
    report()
