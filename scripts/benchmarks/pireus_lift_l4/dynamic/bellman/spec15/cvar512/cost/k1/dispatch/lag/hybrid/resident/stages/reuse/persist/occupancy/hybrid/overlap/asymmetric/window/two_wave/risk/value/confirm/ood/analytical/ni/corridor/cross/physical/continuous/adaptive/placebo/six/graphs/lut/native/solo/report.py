"""Run in the receipt directory with the previous native receipt one level up."""
import csv, gzip, hashlib
from pathlib import Path
from collections import Counter
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

def manifest(name):
    return {key:value for value,key in map(str.split,Path(name+'.sha').read_text().splitlines())}

def lines(file):
    return gzip.open(file,'rt').read().splitlines()

cpu=lines('oracle.log.gz')
ref=[tuple(map(int,l.split()[1:])) for l in cpu if l.startswith('selected ')]
old=[tuple(int(row[k]) for k in ['sequence','tick','route']) for row in csv.DictReader(open('../observations.csv'))]
assert sorted(ref)==sorted(old) and len(ref)==1935
assert sum(r for _,_,r in ref)==507
assert 'oracle H16K1 C=21835 rollback=357 eligible=486' in cpu
assert 'fresh 13729 eligible=330 rollback=221' in cpu
for file,hashval in manifest('data').items():
    if file.endswith('.cubin') and file!='panel.cubin':
        assert hashval==manifest('../tested')[file]
counts=Counter(s for s,_,_ in ref)
assert len(counts)==134
arms=['Sync','Chain','Direct']
for name in ('pilot','job'):
    log=lines(name+'.log.gz')
    assert 'NVIDIA L4' in log[2] and log.count('PASS')==1
    assert [l for l in log if l.startswith('verified ')]==['verified 0 2','verified 1 2','verified 2 2','verified 3 1937']
    assert all(log.count(k+': OK')==1 for k in list(manifest('data'))+['solo'])
    if name=='job':
        assert 'diff 0 4' in log and log[-1]=='COMPLETE'
        cold=np.array([list(map(int,l.split()[1:])) for l in log if l.startswith('once ')])
        assert cold.shape==(5,3) and np.all(cold>0)
        print('one pass ms',np.median(cold,0)/1e6,'M/s',1935*65536*1000/np.median(cold,0))
    obs=np.zeros((192,3,12,2))
    n=np.zeros(192)
    for l in log:
        if l.startswith('time '):
            seq,k,rep,arm,gpu,wall=map(int,l.split()[1:])
            assert counts[seq]==k and min(gpu,wall)>0 and not obs[seq,arm,rep,0]
            n[seq]=k
            obs[seq,arm,rep]=gpu,wall
    assert np.all(obs[n>0]>0) and n.sum()==1935
    med=np.median(obs,2)/1000
    rng=np.random.default_rng(49835)
    weights=np.ones((20001,192))
    for family in range(6):
        weights[1:,np.arange(192)%48//8==family]=rng.multinomial(32,[1/32]*32,size=20000)
    draws=(weights@med.reshape(192,6)).reshape(-1,3,2)/(weights@n)[:,None,None]
    with open(name+'.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['metric','arm','value','lo','hi'])
        for metric,values in [('gpu_us',draws[:,:,0]),('wall_us',draws[:,:,1]),
                              ('gpu_Mps',65536/draws[:,:,0]),('wall_Mps',65536/draws[:,:,1])]:
            for label,v in list(zip(arms,values.T))+[('Chain-Sync',values[:,1]-values[:,0]),('Chain-Direct',values[:,1]-values[:,2])]:
                w.writerow([metric,label,*np.round([v[0],*np.percentile(v[1:],[2.5,97.5])],5)])
    print(name, 'batches',int(n.sum()),'sequences',len(counts),'timings',np.count_nonzero(obs[:,:,:,0]))
