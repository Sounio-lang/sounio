"""Check native host logs, CPU score hashes and paired confirmation intervals."""
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

policies = (2, 4, 8, 16, 32, 1)
arms = (3, 4)
manifest = Path(__file__).with_name('manifest.txt').read_text()
profiles, audits, costs = [], [], []
rates = defaultdict(list)
by_seed = defaultdict(dict)
payloads = {}
jobs = set()


def name(policy):
    return "seq" if policy == 1 else str(policy)


def save(path, fields, rows):
    with open(path+'.csv', 'w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(fields.split())
        writer.writerows(rows)


def audit_job(index):
    """Parse all replicas but count each independent seed only once."""
    lines = Path(f'{index}.log').read_text().splitlines()
    job = int(lines[0].split('=')[1])
    assert job not in jobs
    jobs.add(job)
    assert 'NVIDIA L4' in lines[2]
    assert lines.count('DYNAMIC_PASS') == 48
    assert not any('DIFF' in l or 'FAIL' in l for l in lines)
    assert all(l in manifest for l in lines[3:6])
    # Later allocations can be checked from the first scores in a compact
    # receipt. Compare SHA-256 from every original native run, in its order.
    path = Path(f'{index}.csv')
    data = path.read_bytes() if path.exists() else None
    assert data or index != 1
    position = records = rollbacks = forks = 0
    timing = defaultdict(list)
    seen = set()
    for line in lines[6:]:
        parts = line.split()
        if parts[0] == 'TABLE':
            table = tuple(map(int, parts[1:]))
        elif line.endswith('  table'):
            assert f'{table[2]} {table[3]} {parts[0]}' in manifest
        elif parts[0] == 'CASE':
            panel,scene,n,noise,cfg,timed,reverse = map(int,parts[1:])
            assert (panel,scene,n,noise) == table and (panel,scene,timed) == (2,0,1)
            assert n in (250,4000) and noise in (0,1)
            policy,arm = divmod(cfg,64)
            assert policy in policies and arm in arms
            key = (n,noise,policy,arm)
            assert key not in seen
            seen.add(key)
            lanes = 1000000//n
            unique = min(256,lanes)
            launches = set()
            clones = []
            records += 2*368*lanes
        elif parts[0] == 'REG_LOCAL':
            registers,local = map(int,parts[1:])
        elif parts[0] == 'SETUP_NS':
            setup = int(parts[1])
        elif parts[0] == 'GRAPH_NS':
            capture = int(parts[1])
        elif parts[0] in ('REPLAY','ASYNC'):
            t,device,wall,submit = map(int,parts[1:])
            assert (t,parts[0]) not in launches and 0 <= t < 23 and min(device,wall,submit)>0
            launches.add((t,parts[0]))
            if t>=2:
                timing[n,policy,arm,parts[0]].append([device,wall,submit])
        elif parts[0] == 'FORK_PASS':
            clones.append(int(parts[1]))
            forks += lanes
        elif parts[0] == 'H2D_D2H_NS':
            costs.append([job,n,noise,name(policy),arm,registers,local,setup,capture,*map(int,parts[1:])])
        elif line == 'DYNAMIC_PASS':
            assert len(launches) == 46 and clones == ([9,14] if arm==4 else [])
        elif line.endswith('  score'):
            if data:
                start = position
                for _ in range(unique):
                    position = data.index(b'\n',position)+1
                raw = data[start:position]
                assert payloads.setdefault(key,raw) == raw
            raw = payloads[key]
            assert hashlib.sha256(raw).hexdigest() == parts[0]
            for i,fields in enumerate(csv.reader(raw.decode().splitlines())):
                assert len(fields)==60
                seed = 7471104+2*1048576+512*noise+256*(n==250)+i
                assert list(map(int,fields[:7])) == [2,0,cfg,seed,n,noise,64<<(i%5)]
                assert list(map(int,fields[41:43])) == [2,0]
                assert [a for a in fields[49].split(';') if a.endswith('r')] == ['95r','245r']
                if index==1:
                    by_seed[policy,arm][seed] = list(map(int,fields[:48]))
            rollbacks += 2*lanes*2
    assert len(seen)==48 and (not data or position==len(data))
    assert len(timing)==48
    for (n,p,v,method),rows in sorted(timing.items()):
        assert len(rows)==42
        device,wall,submit = np.median(rows,axis=0)
        rate = 16e6/wall
        rates[n,p,v,method].append(rate)
        profiles.append([job,n,name(p),v,method,device,wall,submit,rate])
    audits.append([job,records,forks,rollbacks,32*(records+forks)])


for trial in ([1] if '--first' in sys.argv else [1,2,3]):
    audit_job(trial)
control = Path('controls.log').read_text().splitlines()
assert 'CONTROLS_PASS' in control and 'CANARY_PASS' in control
assert sum(l.startswith('DIFF ') for l in control)==13
save('audit','job records forks rollbacks words',audits)
save('profile','job steps policy arm method device_ns wall_ns submit_ns Gsteps_s',profiles)
save('setup','job steps noise policy arm regs local_bytes setup_ns capture_ns upload_ns audit_download_ns',costs)
save('throughput','steps policy arm method min median max',
     ([n,name(p),v,m,min(r),np.median(r),max(r)] for (n,p,v,m),r in sorted(rates.items())))

# Draw the same stratified bootstrap weights once for every comparison.
seeds = sorted(by_seed[1,4])
assert len(seeds)==1012
obs = {key:np.array([rows[i] for i in seeds],dtype=np.int64) for key,rows in by_seed.items()}
strata = obs[1,4][:,4:7]
rng = np.random.default_rng(39574)
weights = np.zeros((10000,len(seeds)),dtype=np.int32)
for label in np.unique(strata,axis=0):
    subset = np.flatnonzero((strata==label).all(axis=1))
    draw = rng.choice(subset,(len(weights),len(subset)),replace=True)
    np.add.at(weights,(np.arange(len(weights))[:,None],draw),1)
assert np.all(weights.sum(axis=1)==len(seeds))


def rm(sse):
    return np.sqrt(np.mean(sse)/250)


def interval(a,b):
    assert np.all(a>0) and np.all(b>0)
    s = weights @ np.stack([a,b],axis=1)
    u,v = np.sqrt(s.T/(len(seeds)*250))
    return [rm(a),rm(b),100*(1-rm(b)/rm(a)),
            *np.percentile(100*(1-v/u),[2.5,97.5]),
            *np.percentile(u-v,[2.5,97.5]),
            sum(a>b),sum(a==b),sum(a<b)]


paired,comparisons,decisions,counts,streams = [],[],[],[],[]
for p in policies:
    ref,x = obs[p,3],obs[p,4]
    assert np.array_equal(ref[:,4:7],strata) and np.array_equal(x[:,4:7],strata)
    age = x[:,26]
    assert np.all((age>=2)&(age<=32)) and (p==1 or np.all(age==p))
    # Audited CPU clone starts with the same prefix, lag and selection as V4.
    for label,col,clone in [('A',21,37),('B',27,38)]:
        paired.append([name(p),label,'fork',*interval(x[:,clone],x[:,col])])
        paired.append([name(p),label,'online',*interval(ref[:,col],x[:,col])])
    paired.append([name(p),'C','online',*interval(ref[:,33],x[:,33])])
    if p!=1:
        for v in arms:
            comparisons.append([name(p),v,*interval(obs[p,v][:,27],obs[1,v][:,27])])
    decisions.append([name(p),age.mean(),*np.percentile(age,[25,50,75,95]),sum(age<=4),
                      sum(age==32),sum(x[:,40]),sum(ref[:,27]!=x[:,38]),
                      sum(ref[:,26]!=age),100*sum(x[:,25])/sum(x[:,38])])
    counts.extend([name(p),t,c] for t,c in sorted(Counter(age).items()))
    for a,b in zip(ref,x):
        streams.append([name(p),b[3],b[4],b[5],b[6],b[26],b[40],b[25],b[38],b[27],a[27]])
stats='refit recall gain_pct low high delta_low delta_high better tied worse'
save('paired','policy regime comparison '+stats,paired)
save('sequential','fixed arm '+stats.replace('refit recall','fixed_rmse sequential_rmse'),comparisons)
save('decisions','policy mean p25 median p75 p95 by4 at32 known_switches online_SSE_mismatch online_stop_mismatch prefix_pct',decisions)
save('stops','policy age count',counts)
save('B','policy seed steps stress amp stop known_switch prefix_sse fork3_sse v4_sse online3_sse',streams)
print('PROBE_PASS',len(jobs),'allocations',sum(a[4] for a in audits),'words')

# Exploratory comparisons, chosen after seeing the primary table.
# A stop time is a data-dependent event, not a randomized assignment.
x = obs[1,4]
age = x[:,26]
rows = []
for lo,hi in [(2,2),(3,4),(5,31),(32,32)]:
    mask=(age>=lo)&(age<=hi)
    z=x[mask]
    rows.append([lo,hi,len(z),z[:,40].sum(),rm(z[:,27]),rm(obs[8,4][mask,27]),
                 100*z[:,27].sum()/x[:,27].sum(),100*z[:,25].sum()/z[:,27].sum()])
save('by_stop','start end n known_switches seq_rmse fixed8_rmse seq_sse_pct prefix_pct',rows)

rows=[]
for noise in (0,1):
    for amp in (64,128,256,512,1024):
        mask=(x[:,5]==noise)&(x[:,6]==amp)
        for p in policies:
            y=obs[p,4][mask]
            rows.append([noise,amp,name(p),len(y),rm(y[:,38]),rm(y[:,27]),np.median(y[:,26])])
save('strata','stress amplitude policy n fork3_rmse v4_rmse median_stop',rows)
save('fixed8','comparator '+stats.replace('refit recall','other_rmse fixed8_rmse'),
     ([name(p),*interval(obs[p,4][:,27],obs[8,4][:,27])] for p in policies if p!=8))
