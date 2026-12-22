"""Run in the material receipt directory. Compare matched whole sequences."""
import csv,gzip
from pathlib import Path
from collections import Counter
import numpy as np

if not __debug__:
    raise RuntimeError('assertions required')

def lines(path):
    return gzip.open(path+'.gz','rt').read().splitlines()

def save(file,rows):
    with open(file,'w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerows(rows)

def manifest(file):
    return {n:h for h,n in map(str.split,Path(file+'.sha').read_text().splitlines())}

ref=[tuple(map(int,l.split()[1:])) for l in lines('../oracle.log') if l.startswith('selected ')]
assert len(ref)==1935 and sum(v[2] for v in ref)==507
counts=Counter(s for s,t,r in ref)
names=['Current','Double','Fused','Indirect']
n=np.array([counts[i] for i in range(192)])
obs=np.zeros((192,4,12,2))
stage={}
traffic={}
for name in ('job','count'):
    log=lines(name+'.log')
    assert log[-1]=='PASS' and 'NVIDIA L4' in log[2]
    assert [l for l in log if l.startswith('verified ')]==[f'verified {j}' for j in range(5 if name=='job' else 4)]
    for key in ['../data','extra']+(['count'] if name=='count' else []):
        assert all(log.count(file+': OK')==1 for file in manifest(key))
    for l in log:
        if l.startswith('time '):
            s,k,r,a,gpu,wall=map(int,l.split()[1:])
            assert k==counts[s] and min(gpu,wall)>0 and not obs[s,a,r,0]
            obs[s,a,r]=gpu,wall
        if l.startswith(('stage ','traffic ')):
            i,a,*values=map(int,l.split()[1:])
            dest=stage if l.startswith('stage ') else traffic
            assert (i,a) not in dest
            dest[i,a]=values
assert np.all(obs[n>0]>0) and len(stage)==len(traffic)==4*1935
rng=np.random.default_rng(50238)
weights=np.ones((20001,192))
for family in range(6):
    weights[1:,np.arange(192)%48//8==family]=rng.multinomial(32,[1/32]*32,size=20000)
med=np.median(obs,2)/1000
draws=(weights@med.reshape(192,8)).reshape(-1,4,2)/(weights@n)[:,None,None]
rows=[['metric','arm','estimate','lo','hi']]
for metric,values in [('gpu_us',draws[:,:,0]),('wall_us',draws[:,:,1]),
                      ('wall_Mps',65536/draws[:,:,1]),('gpu_Mps',65536/draws[:,:,0])]:
    for label,v in list(zip(names,values.T))+[(names[i]+'-'+names[j],values[:,i]-values[:,j]) for i in range(4) for j in range(i)]:
        rows.append([metric,label,*np.round([v[0],*np.percentile(v[1:],[2.5,97.5])],5)])
save('paired.csv',rows)
details=[['seq','tick','D','arm','prepare_us','workers_us','overlap_us','tiles','queued','staging_bytes']]
for i,(seq,tick,route) in enumerate(ref,2):
    for arm,label in enumerate(names):
        start,end,launch,finish=stage[i,arm]
        assert 0<=start<=end<=launch<=finish
        overlap=0
        if arm==1 and i>2 and ref[i-3][0]==seq:
            # Slot reuse prevents overlap with any worker older than i-1.
            _,_,prev,stop=stage[i-1,arm]
            overlap=max(0,min(stop,end)-max(prev,start))
        tiles,queued=traffic[i,arm]
        assert (232<=tiles<=1024 if route else tiles==1024) and (route or not queued)
        # Logical reads + writes for explicit staging only. RetryD covers
        # the whole D batch. StartD is disabled by the previous B route.
        size=65536*(2+136+36+136+136+36) if arm<2 else 65536*4
        if arm==2: size+=72*(tiles*64+route*65536)
        details.append([seq,tick,route,label,(end-start)/1000,(finish-launch)/1000,overlap/1000,tiles,queued,size])
save('detail.csv',details)
summary=[['scope','arm','prep_us','workers_us','overlap_us','tiles','queued','staging_MiB']]
for scope,selector in [('all',lambda r:True),('BB',lambda r:r[2]==0),('BD',lambda r:r[2]==1)]:
    for label in names:
        x=np.array([r[4:] for r in details[1:] if r[3]==label and selector(r)]).mean(0)
        x[-1]/=2**20
        summary.append([scope,label,*np.round(x,5)])
save('stages.csv',summary)
print('PASS',len(ref),len(counts),len(stage),len(traffic),np.count_nonzero(obs[:,:,:,0]))
