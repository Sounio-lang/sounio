"""Full Value-W232 confirmation. Run in the receipt directory."""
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


prior=manifest('../flow')
for k,v in manifest('frozen').items():
    if k.startswith('Indirect') or k=='Flow0.cubin':
        assert v==prior[k]
assert manifest('frozen')['panel.cubin']==manifest('../inputs')['panel.cubin']
for name in ('groups','oracle.log'):
    assert hashlib.sha256(read(name)).hexdigest()==manifest('data')[name]
fresh=seeds('seeds.csv')
assert len(fresh)==13734 and not fresh & seeds('../../../../../../../seeds.csv')
assert all(1015808 <= (x-7471104)%1048576 < 1016832 for x in fresh)
oracle=read('oracle.log').decode().splitlines()
assert 'fresh 13734 eligible=318 rollback=232' in oracle
assert 'oracle H16K1 C=21835 rollback=357 eligible=486' in oracle
partitions=[list(map(int,l.split()[1:])) for l in oracle if l.startswith('sequence ')]
assert sorted(x[0] for x in partitions)==list(range(192))
assert sorted(i for x in partitions for i in x[3:])==list(range(len(fresh)))
g=np.frombuffer(read('groups'),dtype='<u8').reshape(22018,13)[2:].astype(int)
assert np.array_equal(g[:,:3],[list(map(int,l.split()[1:])) for l in oracle if l.startswith('selected ')])
seq,tick,route=g[:,:3].T
n=np.bincount(seq)
assert len(n)==192 and n.min()>0 and n.sum()==22016
for i in range(192):
    assert np.array_equal(tick[seq==i],np.arange(n[i]))
assert np.array_equal(g[:,7],route)
assert np.all(g[tick>0,0]==np.roll(seq,1)[tick>0])
previous=np.where(tick==0,-1,np.roll(route,1))
width=np.where(tick==0,0,np.roll(g[:,8],1))
assert set(width)=={0,232} and np.all(previous[width>0]==0)
log=read('job.log').decode().splitlines()
assert log[0]=='JOB='+Path('jobid').read_text().strip() and log[-1]=='PASS' and 'NVIDIA L4' in log[2]
assert [l for l in log if l.startswith('verified ')]==[f'verified {i}' for i in range(5)]
assert 'resources 0 8 128' in log
for name in ('frozen','data'):
    assert all(log.count(k+': OK')==1 for k in manifest(name))
obs=np.zeros((192,8,2))
stages=np.zeros((22016,2))
for line in log:
    if line.startswith('time '):
        i,k,r,arm,gpu,wall=map(int,line.split()[1:])
        assert 0<=i<192 and 0<=r<8 and arm==0 and k==n[i] and not obs[i,r,0]
        obs[i,r]=gpu,wall
    if line.startswith('stage '):
        j,arm,a,b,c,d=map(int,line.split()[1:])
        assert 2<=j<22018 and arm==0 and 0<=a<=b<=c<d and not stages[j-2,1]
        stages[j-2]=b-a,d-c
assert np.all(obs>0) and np.all(stages[:,1]>0)
stages/=1000
rng=np.random.default_rng(51470)
w=np.ones((50001,192))
for family in range(6):
    w[1:,np.arange(192)%48//8==family]=rng.multinomial(32,[1/32]*32,size=50000)
gpu,wall=((w@np.median(obs,axis=1))/(w@n)[:,None]/1000).T
def ci(v):
    return list(np.round([v[0],*np.percentile(v[1:],[2.5,97.5])],6))
rows=[['metric','estimate','lo','hi']]
for name,x in [('gpu_us',gpu),('wall_us',wall),('gpu_Mps',65536/gpu),('wall_Mps',65536/wall),
               ('retention_pct',100*65536/wall/70.866319)]:
    rows.append([name,*ci(x)])
save('rates',rows)
rows=[['route','count','W232','map_us','graph_us','lo','hi']]
def summarize(label,m):
    v=(w@np.bincount(seq[m],weights=stages[m,1],minlength=192))/(w@np.bincount(seq[m],minlength=192))
    rows.append([label,m.sum(),(width[m]>0).sum(),round(stages[m,0].mean(),4),*ci(v)])
for i in [-1,0,1]:
    for j in [0,1]:
        mask=(previous==i)&(route==j)
        if mask.any():
            label=('start' if i<0 else 'BD'[i])+'BD'[j]
            summarize(label,mask)
            if i==0:
                for k in (0,232):
                    summarize(label+'-W'+str(k),mask&(width==k))
summarize('all',seq>=0)
save('transitions',rows)
print('PASS',n.sum(),len(n),sum(width>0),'interventions')

# Exploratory composition check using the selection rule from 51082.
trace=np.array([list(map(int,l.split()[1:])) for l in oracle if l.startswith('trace ')])
assert np.array_equal(trace[:,:3],g[:,:3]) and np.array_equal(trace[:,5],width)
exclusive=(previous==0)&(width==232)&(trace[:,6]==0)
rows=[['subset','n','BD','map_plus_graph_us','lo','hi','Mps','lo','hi']]
for label,m in [('Value-only',exclusive),('rest',~exclusive),('all',seq>=0)]:
    totals=np.bincount(seq[m],weights=stages[m].sum(1),minlength=192)
    avg=(w@totals)/(w@np.bincount(seq[m],minlength=192))
    rows.append([label,m.sum(),(m&(previous==0)&(route==1)).sum(),*ci(avg),*ci(65536/avg)])
save('composition',rows)
