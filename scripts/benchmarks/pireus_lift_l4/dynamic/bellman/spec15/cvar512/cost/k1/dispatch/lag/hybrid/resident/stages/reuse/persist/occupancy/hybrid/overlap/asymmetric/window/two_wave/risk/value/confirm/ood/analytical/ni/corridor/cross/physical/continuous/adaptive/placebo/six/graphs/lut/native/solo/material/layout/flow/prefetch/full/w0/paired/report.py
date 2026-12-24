"""Paired ablation. Run in the paired receipt directory."""
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions required")


def manifest(path):
    return {k: h for h, k in map(str.split, Path(path).read_text().splitlines())}


def save(path, rows):
    with open(path, 'w') as f:
        csv.writer(f, lineterminator='\n').writerows(rows)


def read(panel):
    p = Path(str(panel))
    orig = Path('..') / p
    job = (p/'jobid').read_text().strip()
    log = gzip.decompress((p/'job.log.gz').read_bytes()).decode().splitlines()
    assert log[0]=='JOB='+job and 'NVIDIA L4' in log[2] and log[-1]=='PASS'
    assert [l for l in log if l.startswith('verified ')] == [f'verified {i}' for i in range(5)]
    for i in range(4):
        assert log.count(f'resources {i} 8 128') == 1
    for path in ('pair.sha', '../frozen.sha', orig/'panel.sha', orig/'data.sha', p/'shadow.sha'):
        for k in manifest(path):
            assert log.count(k+': OK') == 1
    raw = gzip.decompress((orig/'groups.gz').read_bytes())
    assert sha256(raw).hexdigest() == manifest(orig/'data.sha')['groups']
    g = np.frombuffer(raw, dtype='<u8').reshape(22018,7)[2:].astype(int)
    n = np.bincount(g[:,0])
    assert n.size==192 and n.sum()==22016
    active, = [int(l.split()[1]) for l in gzip.decompress((p/'job.err.gz').read_bytes()).decode().splitlines()
               if l.startswith('shadow_active ')]
    assert 0<active<22016
    obs = np.zeros((192,8,2,2))
    timings = [list(map(int,l.split()[1:])) for l in log if l.startswith('time ')]
    assert len(timings)==192*8*2
    for j,(seq,k,rep,arm,graph,gpu,wall) in enumerate(timings):
        assert 0<=seq<192 and k==n[seq] and rep==j//2%8
        turn = (seq+rep)%4
        assert arm==(turn+j)%2 and graph==(arm if turn<2 else 3-arm)
        assert not obs[seq,turn+4*(rep//4),arm,0]
        assert seq==timings[j//16*16][0]
        obs[seq,turn+4*(rep//4),arm]=gpu,wall
    assert np.all(obs>0)
    return job, n, active, obs/1000


def metrics(us):
    a,b = us[...,0], us[...,1]
    return np.stack([a,b,b-a,65536/a,65536/b,65536/a-65536/b,100*(b/a-1)],axis=-1)


names = ['native_us','shadow_us','saved_us','native_Mps','shadow_Mps','gain_Mps','gain_pct']
rows = [['job','source_job','shadow_active',*names]]
obs = []
for c in range(5):
    job, counts, active, values = read(c)
    if c==0:
        n = counts
    assert np.array_equal(n,counts)
    obs.append(values)
    rate = metrics(np.median(values[:,:,:,1],axis=1).sum(0)/n.sum())
    rows.append([job,Path(f'../{c}/jobid').read_text().strip(),active,*rate.round(6)])
    print(*rows[-1], flush=True)
assert len(set(row[0] for row in rows[1:]))==5
save('rates.csv',rows)
obs = np.stack(obs)
# Each set of four contains AB and BA within both capture orders.
specs = [('wall',1,range(8)),('gpu',0,range(8)),
         ('native_captured_first',1,[0,1,4,5]),('shadow_captured_first',1,[2,3,6,7]),
         ('native_runs_first',1,[0,2,4,6]),('shadow_runs_first',1,[1,3,5,7])]
med = np.stack([np.median(obs[...,clock][:,:,list(turns),:],axis=2)
                for _,clock,turns in specs],axis=2)
assert med.shape==(5,192,len(specs),2)
point = metrics(med.sum((0,1))/(5*n.sum()))
rng = np.random.default_rng(52996)
jobs = rng.integers(0,5,(50000,5))
nested = np.empty((len(jobs),len(specs),2))
shared = np.empty((len(jobs),2))
for start in range(0,len(jobs),250):
    chunk = slice(start,start+250)
    copies = jobs[chunk,:,None]
    idx = np.empty((250,5,192),int)
    for family in range(6):
        keys = np.flatnonzero(np.arange(192)%48//8==family)
        idx[:,:,keys] = rng.choice(keys,(250,5,32))
    nested[chunk] = med[copies,idx].sum((1,2))/n[idx].sum((1,2))[:,None,None]
    same = idx[:,:1]
    shared[chunk] = med[copies,same,0].sum((1,2))/(5*n[same].sum((1,2))[:,None])
only = med[:,:,0].sum(1)[jobs].sum(1)/(5*n.sum())
ci = [['scope','metric','estimate','lo','hi']]
tests = [(spec[0],i,nested[:,i]) for i,spec in enumerate(specs)]
for label,i,samples in tests+[('shared',0,shared),('jobs',0,only)]:
    lo,hi = np.percentile(metrics(samples),[2.5,97.5],axis=0)
    for j,name in enumerate(names):
        ci.append([label,name,*np.round([point[i,j],lo[j],hi[j]],6)])
        if name=='gain_pct':
            print(*ci[-1])
save('intervals.csv',ci)
