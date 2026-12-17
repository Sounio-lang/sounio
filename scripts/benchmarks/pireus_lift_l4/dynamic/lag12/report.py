"""Check native host logs, CPU score hashes and paired confirmation intervals."""
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

policies = (67, 68, 69, 70)
arms = (3, 4)
manifest = Path(__file__).with_name('manifest.txt').read_text()
profiles, audits, costs = [], [], []
rates = defaultdict(list)
by_seed = defaultdict(dict)
payloads = {}
jobs = set()


def name(policy):
    return "ABCD"[policy-67]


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
    assert lines.count('DYNAMIC_PASS') == 32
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
        elif line.endswith('  dyn.ptx'):
            kernel = parts[0]
        elif parts[0] == 'CASE':
            panel,scene,n,noise,cfg,timed,reverse = map(int,parts[1:])
            assert (panel,scene,n,noise) == table and (panel,scene,timed) == (6,0,1)
            assert n in (250,4000) and noise in (0,1)
            policy,arm = divmod(cfg,64)
            binary = ('veto.ptx','progressive.ptx','late.ptx','bridge.ptx')[policy-67]
            assert f'{kernel}  {binary}' in manifest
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
            assert len(launches) == 46 and clones == ([9,14,18] if arm==4 else [])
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
                assert len(fields)==63
                seed = 7471104+6*1048576+512*noise+256*(n==250)+i
                assert list(map(int,fields[:7])) == [6,0,cfg,seed,n,noise,64<<(i%5)]
                assert list(map(int,fields[41:43])) == [2,0]
                assert [a for a in fields[49].split(';') if a.endswith('r')] == ['95r','245r']
                if index==1:
                    by_seed[policy,arm][seed] = list(map(int,fields[:48]+fields[60:]))
            rollbacks += 2*lanes*2
    assert len(seen)==32 and (not data or position==len(data))
    assert len(timing)==32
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
seeds = sorted(by_seed[67,4])
assert len(seeds)==1012
obs = {key:np.array([rows[i] for i in seeds],dtype=np.int64) for key,rows in by_seed.items()}
strata = obs[67,4][:,4:7]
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


paired, decisions, changes, strata_rows = [], [], [], []
for event, outcome, fork, choice in [('B',27,38,49),('C',33,48,50)]:
    for p in policies:
        ref,x = obs[p,3],obs[p,4]
        assert np.array_equal(ref[:,4:7],strata) and np.array_equal(x[:,4:7],strata)
        age = x[:,outcome-1]
        assert set(age) <= {8}
        assert set(x[:,choice]) <= ({0,1,2,3} if p==67 else {0,1,2,10,12,16})
        a,b = x[:,fork],x[:,outcome]
        empty = x[:,choice]==2
        assert np.array_equal(a[empty],b[empty])
        decisions.append([event,name(p),sum(age==8),
                          *(sum(x[:,choice]==k) for k in (0,1,2,10,12,3 if p==67 else 16)),sum(a!=b)])
        for label,control in [('fork',a),('online',ref[:,outcome]),
                              ('A_v4',obs[67,4][:,outcome]),
                              ('B_v4',obs[68,4][:,outcome]),
                              ('C_v4',obs[69,4][:,outcome]),
                              ('fixed_v3',obs[67,3][:,outcome])]:
            paired.append([event,name(p),label,*interval(control,b)])
        for n,noise,amp in np.unique(strata,axis=0):
            mask = (strata==[n,noise,amp]).all(axis=1)
            strata_rows.append([event,name(p),n,noise,amp,sum(mask),sum(empty[mask]),
                                rm(a[mask]),rm(b[mask]),rm(ref[mask,outcome])])
        # Difference of percent gains uses the same resampled streams.
        u,v = (weights @ np.stack([a,b],axis=1)).T
        gain = 100*(1-np.sqrt(v/u))
        point = 100*(1-rm(b)/rm(a))
        if p==67:
            base,base_point = gain,point
        changes.append([event,name(p),point-base_point,*np.percentile(gain-base,[2.5,97.5])])
save('paired','event policy reference rmse_ref rmse_v4 gain_pct lo hi delta_lo delta_hi wins ties losses',paired)
save('decisions','event policy initial8 H0 H1 empty veto10 veto12 veto16 differing_sse',decisions)
save('changes','event policy gain_change_pp lo hi',changes)
save('strata','event policy steps noise amplitude seeds empty rmse_fork rmse_v4 rmse_online_v3',strata_rows)
print('PASS',sorted(jobs),len(seeds),'paired seeds')

# Exploratory concentration of excess squared error. Keep all seeds in
# the primary estimates, including the most influential losses.
impact = []
for p in policies:
    x = obs[p,4]
    for event,outcome,fork in [('B',27,38),('C',33,48)]:
        excess = x[:,outcome]-x[:,fork]
        for n,noise,amp in np.unique(strata,axis=0):
            mask = (strata==[n,noise,amp]).all(axis=1)
            z = excess[mask]
            impact.append([event,name(p),n,noise,amp,sum(z<0),sum(z==0),sum(z>0),
                           sum(z),sum(excess),100*sum(z)/sum(excess) if sum(excess) else ''])
save('impact','event policy steps noise amplitude wins ties losses excess_sse total_excess_sse net_share_pct',impact)
# Descriptive contrasts at the first possible stop in the continuous B arm.
rows = []
for event,outcome,choice in [('B',27,49),('C',33,50)]:
    assert not np.any(obs[69,4][:,choice]==10)
    for t in (10,12,16):
        mask = obs[68,4][:,choice]==t
        for p,q in [(68,69),(68,70),(69,70)]:
            d = obs[q,4][mask,outcome]-obs[p,4][mask,outcome]
            rows.append([event,t,name(p),name(q),len(d),sum(d<0),sum(d==0),sum(d>0),int(d.sum())])
save('early','event stop_B ref candidate seeds wins ties losses delta_sse',rows)

# Exploratory influence of one stream on the pooled C contrast.
sensitivity = []
for ref,candidate in [(67,68),(67,69),(67,70),(68,69),(68,70),(69,70)]:
    u,v = (obs[p,4][:,33] for p in (ref,candidate))
    gains = 100*(1-np.sqrt((v.sum()-v)/(u.sum()-u)))
    sensitivity.append([name(ref),name(candidate),sum(u!=v),min(gains),max(gains)])
save('influence','ref candidate changed min_leave_one_out_pct max_leave_one_out_pct',sensitivity)
