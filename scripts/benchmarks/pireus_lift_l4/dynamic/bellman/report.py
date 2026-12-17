"""Check archived outcomes, prefix decisions and paired contrasts."""
from pathlib import Path
import csv, hashlib, json, sys
from collections import defaultdict
import numpy as np
from train import features, predict

root=Path(__file__).resolve().parent
models=json.loads((root/'models.json').read_text())
names=['fixed','gram','wait',*models]
rng=np.random.default_rng(41809)

def save(name,header,rows):
    with open(name+'.csv','w',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def check(name):
    log=Path(name+'.log').read_text().splitlines()
    assert 'NVIDIA L4' in log[2] and not any('FAIL' in s or 'DIFF' in s for s in log)
    manifest=(root/(name+'.sha256')).read_text().splitlines()
    assert log[3:3+len(manifest)]==manifest
    print(log[0],name)
    return log[3+len(manifest):],{k:v for v,k in map(str.split,manifest)}

def timing():
    log,hashes=check('speed')
    data=Path('speed.csv').read_bytes().splitlines(keepends=True)
    pos=0
    seen=set()
    rates=defaultdict(list)
    online=defaultdict(list)
    for l in log:
        p=l.split()
        if l.startswith('TABLE '):
            panel,n,noise=map(int,p[1:])
            assert panel==52
            lanes=256 if n==250 else 250
        if l.startswith('CASE '):
            arm=p[1]
            assert arm in names and (n,noise,arm) not in seen
            seen.add((n,noise,arm))
            launched=set()
            forks=[]
        if l.endswith('  dyn.ptx'):
            assert hashes[arm+'.ptx']==p[0]
        if l.startswith(('REPLAY ','ASYNC ')):
            t,dev,wall,sub=map(int,p[1:])
            assert 0<=t<23 and min(dev,wall,sub)>0
            launched.add((p[0],t))
            if t>=2:
                rates[arm,n,p[0]].append(wall)
        if l.startswith('FORK_PASS'):
            forks.append(int(p[1]))
        if l=='DYNAMIC_PASS':
            assert len(launched)==46 and forks==[9,14,18]
        if l.endswith('  score'):
            raw=b''.join(data[pos:pos+lanes])
            pos+=lanes
            assert sha(raw)==p[0]
            for i,row in enumerate(csv.reader(raw.decode().splitlines())):
                seed=7471104+52*1048576+512*noise+256*(n==250)+i
                assert int(row[3])==seed and row[41:43]==['2','0']
                assert [s for s in row[49].split(';') if s.endswith('r')]==['95r','245r']
                online[arm].append([int(row[27]),int(row[33])])
    assert len(seen)==log.count('DYNAMIC_PASS')==76 and pos==len(data)
    assert all(len(t)==42 for t in rates.values())
    save('throughput','arm async250 replay250 async4000 replay4000 onlineB onlineC',
         [[a,*[16e6/np.median(rates[a,n,m]) for n in (250,4000) for m in ('ASYNC','REPLAY')],
           *np.sqrt(np.mean(online[a],axis=0)/250)] for a in names])

if '--held' not in sys.argv:
    timing()
if '--speed' in sys.argv:
    sys.exit()

log,hashes=check('held')
assert log.count('MATCH_PASS')==26
assert 'states: OK' in log and 'test.csv: OK' in log
# Match each measured kernel to the one used for the cloned evaluation.
for line in (root/'speed.sha256').read_text().splitlines():
    h,file=line.split()
    if file.endswith('.ptx'):
        assert hashes[file]==h
frames=Path('held.csv').read_bytes().splitlines(keepends=True)
n=16192
num=len(frames)-26*n
assert num>0
assert sha(b''.join(frames[:num]))==(root/'test.sha256').read_text().splitlines()[1].split()[0]
x=np.loadtxt(frames[:num],delimiter=',',dtype=np.int64)
cases=[l.split()[1:] for l in log if l.startswith('CASE ')]
scores=[l.split()[0] for l in log if l.endswith('  scores')]
kernels=[l.split()[0] for l in log if l.endswith('  dyn.ptx')]
assert [a for a,i,p in cases]==names+['counterfactual']*7
assert len(scores)==len(kernels)==26
expected=[]
blocks=set()
for panel in range(60):
    for size,lanes in [(250,256),(4000,250)]:
        for noise in (0,1):
            seeds=7471104+panel*1048576+noise*512+256*(size==250)+np.arange(lanes)
            for seed in seeds:
                for j in range(1+(size==4000)):
                    b=seed%32+320*(seed//32)+32*j
                    assert b not in blocks
                    blocks.add(b)
            if panel>=52:
                expected.extend((seed,w) for w in (224,288) for seed in seeds)
rows=[]
for i,(a,idx,probe) in enumerate(cases):
    raw=frames[num+i*n:num+(i+1)*n]
    assert sha(b''.join(raw))==scores[i] and kernels[i]==hashes[a+'.ptx']
    r=np.loadtxt(raw,dtype=np.int64,delimiter=',')
    assert np.array_equal(r[:,:2],expected)
    rows.append(r)
data=np.stack(rows,axis=1)
hit=data[:,0,2]==3
assert np.array_equal(data[hit,0,:2],x[:,[1,5]])
assert np.all(data[~hit,:19,3]==data[~hit,0,3,None])
assert np.array_equal(data[hit,0,3],x[:,8])
assert np.array_equal(data[hit,1,2:],x[:,9:11])
assert np.array_equal(data[hit,19:,3],x[:,11::6])
assert np.all(data[hit,19:,2]==np.arange(10,17))

eligible=np.arange(10,17)>=x[:,7,None]
for k,(arm,trees) in enumerate(models.items(),3):
    f=features(x,arm[1]=='R')
    stop=np.full(len(x),16)
    for j in reversed(range(6)):
        score=predict(trees[str(j+10)],{a:b[:,j] for a,b in f.items()})
        stop[eligible[:,j] & (score<=0)]=j+10
    assert np.array_equal(data[hit,k,2],stop)
    assert np.array_equal(data[hit,k,3],x[:,11::6][np.arange(len(x)),stop-10])
# Independently reconstruct both baselines and the previous pooled Wait.
_,tr,det,*_=x[:,11:].reshape(-1,7,6).transpose(2,0,1)
for k,accept in [(1,(8*det>=tr**2)&(tr>=32*x[:,6,None])),
                 (2,(16*det>=tr**2)&(np.arange(10,17)>=15))]:
    ok=eligible&accept
    ok[:,-1]=True
    stop=ok.argmax(1)
    assert np.array_equal(np.minimum(data[hit,k,2],16),stop+10)
    assert np.array_equal(data[hit,k,3],x[:,11::6][np.arange(len(x)),stop])

metrics,contrasts,effects,ages=[],[],[],[]
simultaneous=[]
for label,w in [('C',288),('B',224)]:
    event=data[:,0,1]==w
    sub=data[event&hit]
    sse=sub[:,:19,3]
    rm=np.sqrt(sse/250)
    forced=np.sqrt(sub[:,19:,3]/250)
    best=forced.min(axis=1)
    feasible=np.where(eligible[x[:,5]==w],forced,np.inf).min(axis=1)
    assert np.all(rm>=feasible[:,None])
    m=len(sub)
    print(label,m)
    weights=rng.multinomial(m,np.full(m,1/m),size=10000)/m
    W=np.vstack([np.full(m,1/m),weights])
    avg=W@rm
    pool=np.sqrt(W@sse/250)
    def ci(v):
        return [v[0],*np.percentile(v[1:],[2.5,97.5])]
    for k,a in enumerate(names):
        metrics.append([label,a,m,pool[0,k],avg[0,k],(rm[:,k]-best).mean(),
                        (rm[:,k]-feasible).mean(),np.sqrt(data[event,k,3].mean()/250)])
        if k:
            ages.append([label,a,*np.bincount(np.minimum(sub[:,k,2],16)-10,minlength=7)])
        for j in (0,1):
            if k==j: continue
            delta=sse[:,k]-sse[:,j]
            contrasts.append([label,a,names[j],*ci(avg[:,k]-avg[:,j]),*ci(pool[:,k]-pool[:,j]),
                              (delta<0).sum(),(delta==0).sum(),(delta>0).sum()])
    main=[]
    for factor,ids in [('size',('8','1')),('features',('R','G')),('backup',('B','M'))]:
        pos=['size','features','backup'].index(factor)
        def group(key):
            return avg[:,[i for i,a in enumerate(names) if i>=3 and a[pos]==key]].mean(1)
        change=group(ids[0])-group(ids[1])
        main.append((factor,change))
        effects.append([label,factor,*ids,*ci(change)])
    if label=='C':
        # Exploratory simultaneous intervals using centered bootstrap deviations
        # divided by the bootstrap SD of each contrast, separately per family.
        def adjust(family,cols):
            v=np.column_stack([delta for name,delta in cols])
            sd=v[1:].std(axis=0,ddof=1)
            assert np.all(sd>0)
            critical=np.quantile(np.abs((v[1:]-v[0])/sd).max(axis=1),0.95)
            for (name,delta),width in zip(cols,critical*sd):
                simultaneous.append([family,name,*ci(delta),delta[0]-width,delta[0]+width])
        adjust('effects',main)
        adjust('regret',[(a+'-'+names[j],avg[:,k]-avg[:,j])
                         for k,a in enumerate(names) if k>=3 for j in (0,1)])
        adjust('pooled',[(a+'-'+names[j],pool[:,k]-pool[:,j])
                         for k,a in enumerate(names) if k>=3 for j in (0,1)])
        adjust('backup_by_cell',[(str(size)+kind+'B-M',
            avg[:,names.index(str(size)+kind+'B')]-avg[:,names.index(str(size)+kind+'M')])
            for size in (1,2,4,8) for kind in ('G','R')])
        adjust('interaction',[(kind+'-RminusG',np.mean([
            avg[:,names.index(str(size)+'R'+kind)]-avg[:,names.index(str(size)+'G'+kind)]
            for size in (1,2,4,8)],axis=0)) for kind in ('M','B')])
save('simultaneous','family contrast delta lo hi adjusted_lo adjusted_hi',simultaneous)
save('metrics','event arm crossings pooled mean regret feasible all_pooled',metrics)
save('contrasts','event arm reference d_regret lo hi d_pooled lo_pool hi_pool wins ties losses',contrasts)
save('effects','event factor left right d_regret lo hi',effects)
save('stops','event arm t10 t11 t12 t13 t14 t15 t16',ages)
