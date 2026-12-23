"""Three paired actions on identical 52355 sequences. Run in the counter receipt."""
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("assertions required")


def manifest(name):
    return {k:h for h,k in map(str.split,Path(name+'.sha').read_text().splitlines())}


def save(name,rows):
    with open(name+'.csv','w') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)


def ci(x):
    return list(np.round([x[0],*np.percentile(x[1:],[2.5,97.5])],6))


def checked(name):
    data=gzip.open('../'+name+'.gz','rb').read()
    assert hashlib.sha256(data).hexdigest()==manifest('../data')[name]
    return data


g=np.frombuffer(checked('groups'),dtype='<u8').reshape(22018,13)[2:].astype(int)
oracle=checked('oracle.log').decode().splitlines()
assert 'fresh 13734 eligible=318 rollback=232' in oracle
assert 'oracle H16K1 C=21835 rollback=357 eligible=486' in oracle
assert np.array_equal(g[:,:3],[list(map(int,l.split()[1:])) for l in oracle if l.startswith('selected ')])
seq,tick,route=g[:,:3].T
n=np.bincount(seq)
assert len(n)==192 and n.min()>0 and n.sum()==22016
for i in range(192):
    assert np.array_equal(tick[seq==i],np.arange(n[i]))
prev=np.where(tick==0,-1,np.roll(route,1))
width=np.where(tick==0,0,np.roll(g[:,8],1))
assert set(width)=={0,232} and np.all(prev[width>0]==0)
assert manifest('../frozen')['Flow0.cubin']==manifest('../../flow')['Flow0.cubin']
names=['W0','W232','Value']
obs=np.zeros((192,12,3,2))
stage=np.zeros((22016,6,3))
order=np.zeros((192,12),int)
with gzip.open('job.log.gz','rt') as f:
    header=[]
    for line in f:
        if line.startswith('time '):
            i,k,r,a,gpu,wall=map(int,line.split()[1:])
            assert 0<=i<192 and 0<=r<12 and 0<=a<3 and n[i]==k
            assert not obs[i,r,a,0] and min(gpu,wall)>0
            perm=(i+r)%6
            assert a==(perm+(1 if perm<3 else 2)*order[i,r])%3
            order[i,r]+=1
            obs[i,r,a]=gpu,wall
        elif line.startswith('stage '):
            j,a,r,t0,t1,t2,t3=map(int,line.split()[1:])
            assert 2<=j<22018 and 0<=a<3 and 6<=r<12
            assert 0<=t0<=t1<=t2<t3 and not stage[j-2,r-6,a]
            stage[j-2,r-6,a]=(t3-t2)/1000
        else:
            header.append(line.strip())
assert header[0]=='JOB='+Path('jobid').read_text().strip() and 'NVIDIA L4' in header[2]
assert line.strip()=='PASS'
assert [l for l in header if l.startswith('verified ')]==[f'verified {i}' for i in range(5)]
for a in range(3):
    assert f'resources {a} 8 128' in header
for name in ('../frozen','../data','counter'):
    assert all(header.count(k+': OK')==1 for k in manifest(name))
assert np.all(order==3) and np.all(obs>0) and np.all(stage>0)

rng=np.random.default_rng(52355)
w=np.ones((50001,192))
for family in range(6):
    w[1:,np.arange(192)%48//8==family]=rng.multinomial(32,[1/32]*32,size=50000)
med=np.median(obs[:,:6],axis=1)/1000
us=(w@med.reshape(192,6)).reshape(-1,3,2)/(w@n)[:,None,None]
rows=[['metric','contrast','estimate','lo','hi']]
contrasts=[(1,0),(2,0),(2,1)]
for metric,values in [('wall_us',us[:,:,1]),('wall_Mps',65536/us[:,:,1]),('gpu_Mps',65536/us[:,:,0])]:
    for arm,v in zip(names,values.T):
        rows.append([metric,arm,*ci(v)])
    for i,j in contrasts:
        rows.append([metric,names[i]+'-'+names[j],*ci(values[:,i]-values[:,j])])
save('rates',rows)

def means(mask):
    counts=np.bincount(seq[mask],minlength=192)
    sums=np.zeros((192,3))
    np.add.at(sums,seq[mask],stage[mask].mean(axis=1))
    return (w@sums)/(w@counts)[:,None]

rows=[['group','batches','arm_or_delta','mean_us','lo','hi']]
decomp=[['route','term','estimate_us','lo','hi']]
for label,mask in [('start',tick==0),('BB',(prev==0)&(route==0)),('BD',(prev==0)&(route==1)),
                   ('DB',(prev==1)&(route==0)),('DD',(prev==1)&(route==1)),('all',tick>=0)]:
    groups=[(label,mask)]
    if label in ('BB','BD'):
        groups.extend([(label+'-S',mask&(width==232)),(label+'-U',mask&(width==0))])
    for group,m in groups:
        x=means(m)
        for name,v in zip(names,x.T):
            rows.append([group,int(m.sum()),name,*ci(v)])
        for i,j in contrasts:
            rows.append([group,int(m.sum()),names[i]+'-'+names[j],*ci(x[:,i]-x[:,j])])
    if label not in ('BB','BD'):
        continue
    s0,s1,sv=means(mask&(width==232)).T
    u0,u1,uv=means(mask&(width==0)).T
    action=s1-s0
    selection=s0-u0
    residual=sv-s1+u0-uv
    assert np.allclose(action+selection+residual,sv-uv)
    for term,v in [('natural',sv-uv),('action_S',action),('selection_W0',selection),
                   ('residual',residual),('action_U',u1-u0),('interaction',action-(u1-u0)),
                   ('selection_W232',s1-u1)]:
        decomp.append([label,term,*ci(v)])
    if label=='BD':
        assert mask.sum()==2273 and (mask&(width==232)).sum()==1032
        decomp.append([label,'change_from_52355',*ci(sv-uv-342.876891)])
save('transitions',rows)
save('decomposition',decomp)
print('PASS',len(n),n.sum(),obs[:,:,:,0].size,stage.size)

# Exploratory diagnostic. Reconstruct the action-only cost of the natural
# choices from matched fixed arms, excluding any arm offset at width zero.
action=(stage[:,:,1]-stage[:,:,0]).mean(1)
rows=[['subset','n','delta_us','lo','hi','per_total_batch_us','lo','hi']]
for name,mask in [('selected_BB',(width==232)&(route==0)),
                  ('selected_BD',(width==232)&(route==1)),
                  ('selected',width==232),('prior_D',prev==1)]:
    cost=w@np.bincount(seq[mask],weights=action[mask],minlength=192)
    rows.append([name,mask.sum(),*ci(cost/(w@np.bincount(seq[mask],minlength=192))),*ci(cost/(w@n))])
save('diagnostic',rows)
