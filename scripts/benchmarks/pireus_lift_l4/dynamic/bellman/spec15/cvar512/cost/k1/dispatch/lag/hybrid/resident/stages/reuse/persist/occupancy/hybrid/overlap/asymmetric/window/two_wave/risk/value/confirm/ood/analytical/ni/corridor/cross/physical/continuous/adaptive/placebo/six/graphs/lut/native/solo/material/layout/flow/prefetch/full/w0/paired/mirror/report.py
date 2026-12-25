"""Mirrored GP2 analysis. Run in the receipt directory."""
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
    orig = Path("../..") / p
    job = (p/'jobid').read_text().strip()
    log = gzip.decompress((p/'job.log.gz').read_bytes()).decode().splitlines()
    assert log[0]=='JOB='+job and 'NVIDIA L4' in log[2] and log[-1]=='PASS'
    assert [l for l in log if l.startswith('verified ')] == [f'verified {i}' for i in range(5)]
    for i in range(4):
        assert log.count(f'resources {i} 8 128') == 4
    for path in ('mirror.sha', '../../frozen.sha', orig/'panel.sha', orig/'data.sha', p/'shadow.sha'):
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
    assert (p/'shadow.sha').read_bytes()==(Path('..')/p/'shadow.sha').read_bytes()
    obs = np.zeros((192,4,4,2,2))
    timings = [list(map(int,l.split()[1:])) for l in log if l.startswith('time ')]
    assert len(timings)==192*32
    order = [0,1,3,2]
    seqs = g[g[:,1]==0,0]
    for j,(seq,k,rep,arm,graph,layout,gpu,wall) in enumerate(timings):
        assert seq==seqs[j//32] and k==n[seq] and rep==j//4%2
        assert layout==(seq+order[j//8%4])%4
        assert graph==(seq//4+layout+order[3-j%4 if rep else j%4])%4
        assert arm==int(layouts[layout][graph]=='B')
        assert not obs[seq,layout,graph,rep,0]
        obs[seq,layout,graph,rep]=gpu,wall
    assert np.all(obs>0)
    return job, n, active, obs.mean(axis=3)/1000


layouts = ['ABBA','BAAB','AAAA','BBBB']


def contrasts(us):
    # Last two axes are layout and capture index.
    ab,ba,aa,bb = np.moveaxis(us,-2,0)
    inside = np.array([False,True,True,False])
    a = np.where(inside,ba,ab)
    b = np.where(inside,ab,ba)
    mean = lambda x: x.mean(axis=-1)
    gap = lambda x: mean(x[...,1:3])-mean(x[...,[0,3]])
    effect = mean(b-a)
    pos = gap((a+b)/2)
    results = dict(native_us=mean(a),value_us=mean(b),
                   native_Mps=65536/mean(a),value_Mps=65536/mean(b),
                   predictor_us=effect,removal_gain_pct=100*effect/mean(a),
                   controls_us=mean(bb-aa),mixed_minus_controls_us=effect-mean(bb-aa),
                   inner_outer_us=pos,inner_outer_A_us=gap(a),inner_outer_B_us=gap(b),
                   interaction_us=gap(b-a),AAAA_inner_outer_us=gap(aa),
                   BBBB_inner_outer_us=gap(bb),controls_interaction_us=gap(bb-aa),
                   ABBA_B_minus_A_us=gap(ab),BAAB_B_minus_A_us=-gap(ba))
    for i in range(4):
        results[f'slot{i}_cost_us']=(b-a)[...,i]
        results[f'slot{i}_offset_us']=((a+b)[...,i]-mean(a+b))/2
        results[f'slot{i}_control_us']=(bb-aa)[...,i]
        results[f'slot{i}_control_offset_us']=((aa+bb)[...,i]-mean(aa+bb))/2
    return results


def report():
    rows = [['job','original','active','native_Mps','value_Mps','predictor_us',
             'inner_outer_us','interaction_us','controls_us']]
    obs = []
    for c in range(5):
        job, counts, active, values = read(c)
        if c==0:
            n = counts
        assert np.array_equal(n,counts)
        obs.append(values)
        rates = contrasts(values[...,1].sum(0)/n.sum())
        rows.append([job,Path(f'../../{c}/jobid').read_text().strip(),active,
                     *(round(rates[key],6) for key in rows[0][3:])])
        print(*rows[-1],flush=True)
    assert len({row[0] for row in rows[1:]})==5
    save('rates.csv',rows)
    obs = np.stack(obs)
    point = obs.sum((0,1))/(5*n.sum())
    rng = np.random.default_rng(53837)
    jobs = rng.integers(0,5,(50000,5))
    nested = np.empty((len(jobs),4,4,2))
    shared = np.empty((len(jobs),4,4))
    for start in range(0,len(jobs),200):
        chunk = slice(start,start+200)
        copies = jobs[chunk,:,None]
        idx = np.empty((200,5,192),int)
        for family in range(6):
            keys = np.flatnonzero(np.arange(192)%48//8==family)
            idx[:,:,keys] = rng.choice(keys,(200,5,32))
        nested[chunk] = obs[copies,idx].sum((1,2))/n[idx].sum((1,2))[:,None,None,None]
        same = idx[:,:1]
        shared[chunk] = obs[...,1][copies,same].sum((1,2))/(5*n[same].sum((1,2))[:,None,None])
    only = obs[...,1].sum(1)[jobs].sum(1)/(5*n.sum())
    ci = [['scope','metric','estimate','lo','hi']]
    for label,i,samples in [('wall',1,nested[...,1]),('gpu',0,nested[...,0]),
                            ('shared',1,shared),('jobs',1,only)]:
        est = contrasts(point[...,i])
        for key,values in contrasts(samples).items():
            ci.append([label,key,*np.round([est[key],*np.percentile(values,[2.5,97.5])],6)])
    save('intervals.csv',ci)
    slots = [['layout','slot','arm','wall_us','lo','hi','device_us']]
    for j,name in enumerate(layouts):
        for k,arm in enumerate(name):
            slots.append([name,k,arm,*np.round([point[j,k,1],
                          *np.percentile(nested[:,j,k,1],[2.5,97.5]),point[j,k,0]],6)])
    save('slots.csv',slots)


if __name__=='__main__':
    report()
