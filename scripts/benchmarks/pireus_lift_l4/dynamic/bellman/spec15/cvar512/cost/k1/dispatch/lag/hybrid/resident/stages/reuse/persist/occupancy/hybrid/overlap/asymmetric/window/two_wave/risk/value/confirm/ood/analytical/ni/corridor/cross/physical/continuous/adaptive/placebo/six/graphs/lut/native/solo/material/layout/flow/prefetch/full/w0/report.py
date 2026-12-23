"""Five native W0 jobs. Run from the receipt directory with assertions enabled."""
import csv
import gzip
import hashlib
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions required")


def read(name):
    return gzip.open(name+'.gz','rb').read()


def manifest(name):
    return {k:h for h,k in map(str.split, Path(name+'.sha').read_text().splitlines())}


def save(name,rows):
    with open(name+'.csv','w') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)


def seeds(name):
    with open(name) as f:
        return {int(row['seed']) for row in csv.DictReader(f)}


frozen = manifest('frozen')
assert 'policy.cubin' not in frozen
for k, v in frozen.items():
    if k not in ('w0', 'oracle'):
        assert manifest('../frozen')[k] == v
used = set()
prior = {x.name:x/'seeds.csv' for x in Path.cwd().parents}
for name in 'persist ni corridor adaptive placebo six graphs lut native full'.split():
    used.update(seeds(prior[name]))
rows = [['job','fresh','eligible','rollback','BB','BD','DB','DD',
         'gpu_us','wall_us','gpu_Mps','wall_Mps','MHz','W','C']]
med = np.empty((5,192,2))
jobs = set()
for panel in range(5):
    path = f'{panel}/'
    job = Path(path+'jobid').read_text().strip()
    assert job not in jobs
    jobs.add(job)
    data = manifest(path+'data')
    for k in ('oracle.log','groups'):
        assert hashlib.sha256(read(path+k)).hexdigest() == data[k]
    oracle = read(path+'oracle.log').decode().splitlines()
    assert 'oracle H16K1 C=21835 rollback=357 eligible=486' in oracle
    tag, count, hot, rolled = oracle[3].split()
    fresh = seeds(path+'seeds.csv')
    assert tag=='fresh' and len(fresh)==int(count) and not fresh & used
    assert {(s-7471104)//1048576 for s in fresh} == set(range(1160,1480))
    assert all(0 <= (s-7471104)%1048576-1024000-4096*panel < 1024 for s in fresh)
    used.update(fresh)
    parts = [list(map(int,l.split()[1:])) for l in oracle if l.startswith('sequence ')]
    assert sorted(x[0] for x in parts)==list(range(192))
    assert all(x[1]+x[2]==len(x)-3 and min(x[1:3])>0 for x in parts)
    assert sorted(i for x in parts for i in x[3:])==list(range(len(fresh)))
    eligible, rollback = [int(x.split('=')[1]) for x in (hot,rolled)]
    assert eligible==sum(x[1] for x in parts) and 0<rollback<=eligible
    g = np.frombuffer(read(path+'groups'),dtype='<u8').reshape(22018,7)[2:].astype(int)
    assert np.array_equal(g[:,:3],[list(map(int,l.split()[1:])) for l in oracle if l.startswith('selected ')])
    seq,tick,route = g[:,:3].T
    assert set(route)=={0,1}
    if panel==0:
        n = np.bincount(seq)
    assert np.array_equal(n,np.bincount(seq)) and n.size==192 and n.sum()==22016
    for i in range(192):
        assert np.array_equal(tick[seq==i],np.arange(n[i]))
    assert np.all(seq[tick>0]==np.roll(seq,1)[tick>0])
    transitions = np.bincount((2*np.roll(route,1)+route)[tick>0],minlength=4)
    log = read(path+'job.log').decode().splitlines()
    assert log[0]=='JOB='+job and log[-1]=='PASS' and 'NVIDIA L4' in log[2]
    assert [l for l in log if l.startswith('verified ')]==[f'verified {i}' for i in range(5)]
    assert 'resources 0 8 128' in log
    for k in frozen | data | manifest(path+'panel'):
        assert log.count(k+': OK')==1
    obs = np.zeros((192,8,2))
    stages = np.zeros(22016,bool)
    for line in log:
        if line.startswith('time '):
            i,k,r,arm,gpu,wall = map(int,line.split()[1:])
            assert 0<=i<192 and 0<=r<8 and arm==0 and k==n[i] and not obs[i,r,0]
            obs[i,r] = gpu,wall
        if line.startswith('stage '):
            j,arm,a,b,c,d = map(int,line.split()[1:])
            assert 2<=j<22018 and arm==0 and 0<=a<=b<=c<d and not stages[j-2]
            stages[j-2] = True
    assert np.all(obs>0) and stages.all()
    med[panel] = np.median(obs,axis=1)/1000
    sensors = read(path+'job.sensors').decode().splitlines()[1:]
    env = np.median([[float(x.split()[0]) for x in s.split(',')[1:4]] for s in sensors],axis=0)
    us = med[panel].sum(0)/n.sum()
    rows.append([job,count,eligible,rollback,*transitions,*us.round(6),*(65536/us).round(6),*env])
    print(rows[-1], flush=True)
save('rates',rows)

rng = np.random.default_rng(52530)
draws = rng.integers(0,5,(50000,5))
point = med.sum((0,1))/(5*n.sum())
nested = np.empty((len(draws),2))
shared = np.empty_like(nested)
for start in range(0,len(draws),500):
    chunk = slice(start,start+500)
    copies = draws[chunk,:,None]
    idx = np.empty((500,5,192),int)
    for family in range(6):
        template = np.flatnonzero(np.arange(192)%48//8==family)
        idx[:,:,template] = rng.choice(template,(500,5,32))
    nested[chunk] = med[copies,idx].sum((1,2))/n[idx].sum((1,2))[:,None]
    same = idx[:,:1]
    shared[chunk] = med[copies,same].sum((1,2))/(5*n[same].sum((1,2))[:,None])
jobs_only = med.sum(1)[draws].sum(1)/(5*n.sum())
ci = [['resampling','metric','estimate','lo','hi']]
for name, us in [('nested',nested),('shared',shared),('jobs',jobs_only)]:
    for metric, est, samples in [('us',point,us),('Mps',65536/point,65536/us)]:
        for j, clock in enumerate(('gpu','wall')):
            lo,hi = np.percentile(samples[:,j],[2.5,97.5])
            ci.append([name,clock+'_'+metric,*np.round([est[j],lo,hi],6)])
            if metric=='Mps' and clock=='wall':
                print(ci[-1], 'lower > 83', bool(lo>83))
save('intervals',ci)
