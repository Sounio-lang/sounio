"""Run in the Flow16 receipt directory. Compare matched whole sequences."""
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

ref=[tuple(map(int,l.split()[1:])) for l in lines('../../../oracle.log') if l.startswith('selected ')]
assert len(ref)==1935 and sum(v[2] for v in ref)==507
counts=Counter(s for s,t,r in ref)
names=['Base','L','R','LR','P','LP','RP','LRP']
n=np.array([counts[i] for i in range(192)])
obs=np.zeros((192,8,16,2))
stage={}

for k,v in manifest('inputs').items():
    assert manifest('../../../data')[k]==v
for k,v in manifest('flow').items():
    if k.startswith('Indirect'):
        assert manifest('../layout')[k]==v
assert manifest('flow')['Flow0.cubin']==manifest('../layout')['IndirectFlow16.cubin']
log=lines('job.log')
assert log[-1]=='PASS' and 'NVIDIA L4' in log[2]
assert [l for l in log if l.startswith('verified ')]==[f'verified {j}' for j in range(5)]
for key in ('inputs','flow'):
    assert all(log.count(file+': OK')==1 for file in manifest(key))
assert [l for l in log if l.startswith('resources ')]==[f'resources {i} 8 128' for i in range(8)]
import re
resources=[['arm','registers','blocks_per_SM','stack','stores','loads']]
assembly=Path('assembly.txt').read_text()
spills=re.findall(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',assembly)
assert len(spills)==8 and assembly.count('Used 128 registers')==8
for arm,values in zip(names,spills):
    resources.append([arm,128,8,*values])
save('resources.csv',resources)
order=Counter()
for l in log:
    if l.startswith('time '):
        s,k,r,a,gpu,wall=map(int,l.split()[1:])
        assert k==counts[s] and min(gpu,wall)>0 and not obs[s,a,r,0]
        assert a==([0,1,7,2,6,3,5,4][order[s,r]]+r+s)%8
        order[s,r]+=1
        obs[s,a,r]=gpu,wall
    if l.startswith('stage '):
        i,a,*values=map(int,l.split()[1:])
        assert (i,a) not in stage
        stage[i,a]=values
assert np.all(obs[n>0]>0) and len(stage)==8*1935 and len(counts)==134
rng=np.random.default_rng(50996)
weights=np.ones((20001,192))
for family in range(6):
    weights[1:,np.arange(192)%48//8==family]=rng.multinomial(32,[1/32]*32,size=20000)
med=np.median(obs,2)/1000
draws=(weights@med.reshape(192,16)).reshape(-1,8,2)/(weights@n)[:,None,None]
rows=[['metric','arm','estimate','lo','hi']]
for metric,values in [('gpu_us',draws[:,:,0]),('wall_us',draws[:,:,1]),
                      ('wall_Mps',65536/draws[:,:,1]),('gpu_Mps',65536/draws[:,:,0])]:
    for label,v in list(zip(names,values.T))+[(names[i]+'-'+names[j],values[:,i]-values[:,j]) for i in range(8) for j in range(i)]:
        rows.append([metric,label,*np.round([v[0],*np.percentile(v[1:],[2.5,97.5])],5)])
    # Average the four within-cell differences for each factor.
    for mask in range(1,8):
        sign=np.array([(-1)**((mask & ~a).bit_count()) for a in range(8)])
        effect=values@sign/(8>>mask.bit_count())
        rows.append([metric,'factor_'+names[mask],*np.round([effect[0],*np.percentile(effect[1:],[2.5,97.5])],5)])
save('paired.csv',rows)

# Historical conditional fixture throughput is only a scale reference.
history=next(float(r['Mps']) for r in csv.DictReader(open('../../../../screen.csv')) if r['arm']=='Native')
for i,label in enumerate(names):
    print(label,'historical percent',round(100*65536/draws[0,i,1]/history,3))
details=[['seq','tick','D','arm','map_us','workers_us']]
for i,(seq,tick,route) in enumerate(ref,2):
    for arm,label in enumerate(names):
        start,end,launch,finish=stage[i,arm]
        assert 0<=start<=end<=launch<=finish
        details.append([seq,tick,route,label,(end-start)/1000,(finish-launch)/1000])
save('detail.csv',details)
summary=[['scope','arm','map_us','workers_us']]
for scope,selector in [('all',lambda r:True),('BB',lambda r:r[2]==0),('BD',lambda r:r[2]==1)]:
    for label in names:
        x=np.array([r[4:] for r in details[1:] if r[3]==label and selector(r)]).mean(0)
        summary.append([scope,label,*np.round(x,5)])
save('stages.csv',summary)
print('PASS',len(ref),len(counts),len(stage),np.count_nonzero(obs[:,:,:,0]))
