"""Audit matched L4 branches, then estimate uncertainty by resampling streams."""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import train
import json
from collections import defaultdict

rng = np.random.default_rng(41808)
ages = np.arange(10,17)
names = ['Fixed16','Gram','Wait']
manifest = Path(__file__).with_name('manifest.txt').read_text().splitlines()
blocks = set()
for panel in range(24):
    for n,lanes in [(250,256),(4000,250)]:
        for noise in range(2):
            for lane in range(lanes):
                seed = 7471104+panel*1048576+noise*512+256*(n==250)+lane
                for j in range(1+(n==4000)):
                    b = seed%32+320*(seed//32)+32*j
                    assert b not in blocks
                    blocks.add(b)
assert len(blocks)==24*1512


def load(label,first):
    lines = Path(label+'.log').read_text().splitlines()
    assert 'NVIDIA L4' in lines[2] and lines[3:13]==manifest
    assert not any('DIFF' in l or 'FAIL' in l for l in lines)
    raw = Path(label+'.csv').read_bytes().splitlines(keepends=True)
    pos = 0
    expected = [(p,n,z) for p in range(first,first+4) for n in (250,4000) for z in range(2)]
    tables = set()
    for l in lines:
        if l.startswith('TABLE '):
            panel,n,noise = map(int,l.split()[1:])
            assert (panel,n,noise)==expected.pop(0)
            lanes = 1000000//n if n==4000 else 256
            clones, forks = [], []
            passed = False
        if l.endswith('  table'):
            tables.add(l.split()[0])
        if l.startswith('CLONE_PASS'):
            clones.append(tuple(map(int,l.split()[1:])))
        if l.startswith('FORK_PASS '):
            forks.append(int(l.split()[1]))
        if l=='DYNAMIC_PASS':
            assert forks==[9,14,18]
            assert clones==[(g,p) for g in (14,18) for p in range(68,81)]
            passed = True
        if l.endswith('  events'):
            assert passed
            chunk = b''.join(raw[pos:pos+2*lanes])
            assert hashlib.sha256(chunk).hexdigest()==l.split()[0]
            for j,line in enumerate(chunk.splitlines()):
                i = j%lanes
                seed = 7471104+panel*1048576+noise*512+256*(n==250)+i
                assert list(map(int,line.split(b',')[:6]))==[panel,seed,n,noise,64<<(i%5),224+64*(j//lanes)]
            pos += 2*lanes
    assert not expected and pos==len(raw)==8096 and len(tables)==16
    assert lines.count('DYNAMIC_PASS')==16
    x = np.loadtxt(label+'.csv',delimiter=',',dtype=np.int64)
    assert x.shape==(8096,65)
    print(lines[0],label,len(x),'events verified')
    return x


def save(name,header,rows):
    with open(name+'.csv','w',newline='') as out:
        w = csv.writer(out,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)


def paired(sse):
    n = len(sse)
    rm = np.sqrt(sse/250)
    def contrasts(means):
        pooled = np.sqrt(means[:,:3]/250)
        def diff(x):
            return x[:,2,None]-x[:,:2]
        return np.stack([diff(means[:,3:]),diff(pooled),
                         100*(1-pooled[:,2,None]/pooled[:,:2])],axis=2)
    data = np.column_stack([sse,rm])
    point = contrasts(data.mean(axis=0,keepdims=True))
    reps = []
    for _ in range(100):
        w = rng.multinomial(n,np.full(n,1/n),size=100)
        reps.append(contrasts(w@data/n))
    return np.concatenate([point,np.percentile(np.concatenate(reps),[2.5,97.5],axis=0)])


tree = json.loads(Path(__file__).with_name('model.json').read_text())['tree']
d = load('first',16)
if '--first' not in sys.argv:
    d = np.vstack([d,load('second',20)])
metrics,intervals,forecast,stops = [],[],[],[]
selection = []
for window,event in [(288,'C'),(224,'B')]:
    allrows = d[d[:,5]==window]
    assert len(np.unique(allrows[:,1]))==len(allrows)
    inactive = allrows[allrows[:,7]!=3]
    assert np.all(inactive[:,[8,16]]==inactive[:,62,None])
    x = allrows[allrows[:,7]==3]
    if len(x):
        f = x[:,19:61].reshape(-1,7,6)
        tr,det = f[:,:,4],f[:,:,5]
        assert np.all((tr>0)&(tr<=2**30)&(det>=0)&(4*det<=tr**2))
        assert np.all(f[:,:,0]==ages) and np.all(x[:,8]==f[:,-1,1])
        assert np.all((x[:,17]>=10)&(x[:,17]<=16))
        feasible = ages>=x[:,17,None]
        ok = feasible & (tr>=32*x[:,6,None]) & (8*det>=tr**2)
        ok[:,-1] = True
        ix = np.arange(len(x))
        wait = train.stop(tree,x)
        gram = ok.argmax(axis=1)
        for t,col,score in [(wait,61,62),(gram,15,16)]:
            assert np.array_equal(10+t,np.minimum(x[:,col],16))
            assert np.array_equal(x[:,score],f[ix,t,1])
        assert np.all(x[:,61]==wait+10)
        for label,t in [('Wait',wait),('Gram',gram),('FirstEligible',x[:,17]-10)]:
            stops.append([event,label,*np.bincount(t,minlength=7)])
        forced = np.sqrt(f[:,:,1]/250)
        best = forced.min(axis=1)
        allowed = np.where(feasible,forced,np.inf).min(axis=1)
        # Descriptive diagnosis of the only early-stop split. A positive
        # realized contrast means that waiting to 16 would have helped.
        for panel in [-1,*np.unique(x[:,0])]:
            for action in (15,16):
                keep = ((panel==-1)|(x[:,0]==panel)) & (x[:,17]<=15) & (wait+10==action)
                dy = (forced[:,5]-forced[:,6])[keep]
                if len(dy):
                    selection.append([event,panel,action,len(dy),dy.mean(),np.median(dy),
                                      np.clip(dy,-16,16).mean(),(dy<0).sum(),(dy>0).sum(),
                                      dy[dy<0].sum(),dy[dy>0].sum(),dy.min(),dy.max()])
        pred = train.predict(tree,train.features(x))[:,:6]/256
        true = -np.diff(forced,axis=1)
        mask = feasible[:,:6]
        for label,sub in [('all',mask)]+[(str(i),mask&(ages[:6]==i)) for i in ages[:6]]+[
                ('leaf'+str(int(p*256)),mask&(pred==p)) for p in np.unique(pred[mask])]:
            a,b = pred[sub],true[sub]
            if len(a):
                corr = np.corrcoef(a,b)[0,1] if a.std()*b.std()>0 else ''
                forecast.append([event,label,len(a),a.mean(),b.mean(),np.clip(b,-16,16).mean(),
                                 np.sqrt(np.mean((a-b)**2)),np.sqrt(np.mean(b**2)),corr,
                                 (a*b>0).sum(),(b==0).sum(),(b>0).sum()])
    for pop,z in [('cross',x),('all',allrows)]:
        if not len(z):
            continue
        sse = z[:,[8,16,62]]
        for name,v in zip(names,sse.T):
            rm = np.sqrt(v/250)
            regrets = [(rm-best).mean(),(rm-allowed).mean()] if pop=='cross' else ['','']
            metrics.append([event,pop,name,len(z),np.sqrt(v.mean()/250),rm.mean(),*regrets])
        ci = paired(sse)
        for k in range(2):
            delta = sse[:,2]-sse[:,k]
            intervals.append([event,pop,names[k],(delta<0).sum(),(delta==0).sum(),(delta>0).sum(),
                              *ci[:,k,:].T.ravel()])

save('selection','event panel action n mean median clipped earlier_wins later_wins earlier_sum later_sum min max',selection)
save('metrics','event sample policy n pooled mean_rmse regret_10_16 regret_feasible',metrics)
save('intervals','event sample reference wins ties losses d_mean lo hi d_pooled lo_pool hi_pool gain_pct lo_pct hi_pct',intervals)
save('forecast','event group n predicted actual clipped_actual error_rmse zero_rmse r correct ties always_wait_correct',forecast)
save('stops','event policy t10 t11 t12 t13 t14 t15 t16',stops)
if '--first' in sys.argv or '--accuracy' in sys.argv:
    sys.exit()

lines = Path('speed.log').read_text().splitlines()
assert 'NVIDIA L4' in lines[2] and lines[3:13]==manifest
assert not any('DIFF' in l or 'FAIL' in l for l in lines)
hashes = {name:h for h,name in map(str.split,manifest)}
tables = [l for l in Path('first.log').read_text().splitlines() if l.endswith('  table')][:4]
raw = Path('speed.csv').read_bytes().splitlines(keepends=True)
pos = 0
seen = set()
timings = defaultdict(list)
payloads = {}
online = defaultdict(list)
policies = [67,71,80]
for line in lines[13:]:
    p = line.split()
    if not p:
        continue
    if p[0]=='TABLE':
        panel,n,noise = map(int,p[1:])
        assert panel==16
        lanes = 256 if n==250 else 250
    elif line.endswith('  table'):
        assert line==tables.pop(0)
    elif p[0]=='CASE':
        rep,policy = map(int,p[1:])
        key = n,noise,policy
        assert (key,rep) not in seen
        seen.add((key,rep))
        launches,forks = set(),[]
        idx = policies.index(policy)
        name = names[idx]
    elif line.endswith('  dyn.ptx'):
        assert p[0]==hashes[['dyn.ptx','gram.ptx','wait.ptx'][idx]]
    elif p[0] in ('ASYNC','REPLAY'):
        t,device,wall,submit = map(int,p[1:])
        assert (t,p[0]) not in launches and 0<=t<23 and min(device,wall,submit)>0
        launches.add((t,p[0]))
        if t>=2:
            timings[n,name,p[0],rep].append(wall)
    elif p[0]=='FORK_PASS':
        forks.append(int(p[1]))
    elif line=='DYNAMIC_PASS':
        assert len(launches)==46 and forks==[9,14,18]
    elif line.endswith('  score'):
        chunk = b''.join(raw[pos:pos+lanes])
        pos += lanes
        assert hashlib.sha256(chunk).hexdigest()==p[0]
        assert payloads.setdefault(key,chunk)==chunk
        for i,row in enumerate(csv.reader(chunk.decode().splitlines())):
            seed = 7471104+16*1048576+512*noise+256*(n==250)+i
            assert list(map(int,row[:7]))==[16,0,64*policy+4,seed,n,noise,64<<(i%5)]
            assert list(map(int,row[41:43]))==[2,0]
            assert [a for a in row[49].split(';') if a.endswith('r')]==['95r','245r']
            if rep==0:
                online[name].append([int(row[27]),int(row[33])])

assert len(seen)==36 and lines.count('DYNAMIC_PASS')==36 and not tables and pos==len(raw)
assert len(timings)==36 and all(len(v)==42 for v in timings.values())
speed = []
for n in (250,4000):
    for method in ('ASYNC','REPLAY'):
        for name in names:
            rates = [16e6/np.median(timings[n,name,method,r]) for r in range(3)]
            speed.append([n,method,name,np.median(rates),*rates])
save('throughput','steps method policy median_Gsamples_s rep0 rep1 rep2',speed)
save('online','policy B_pooled C_pooled',[[k,*np.sqrt(np.mean(online[k],axis=0)/250)] for k in names])
print(lines[0],'36 timing cases verified')
