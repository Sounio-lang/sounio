"""Audit the crossover and compute matched sequence bootstrap intervals."""
import csv
import gzip
import hashlib
import itertools
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Assertions required")


def manifest(name):
    return {k: h for h, k in map(str.split, Path(name+'.sha').read_text().splitlines())}


def save(name, rows):
    with open(name+'.csv', 'w') as stream:
        csv.writer(stream, lineterminator='\n').writerows(rows)


def ci(x):
    return list(np.round([x[0], *np.percentile(x[1:], [2.5, 97.5])], 6))


def checked(name):
    data = gzip.open('../../'+name+'.gz', 'rb').read()
    assert hashlib.sha256(data).hexdigest() == manifest('../../data')[name]
    return data


def design(seq, r, pos):
    phase = (seq+r) % 12
    k = phase//2
    slot = (k//2 + (1+k%2)*pos) % 3
    if phase%2:
        action = (k+seq//2) % 2
        return slot, action, 1+action
    action = ((0,0,2,1,1,2)[k]+pos) % 3
    return slot, (-action if seq%2 else action) % 3, 0


names = ['W0', 'W232', 'Value']
g = np.frombuffer(checked('groups'), dtype='<u8').reshape(22018, 13)[2:].astype(int)
oracle = checked('oracle.log').decode().splitlines()
assert 'fresh 13734 eligible=318 rollback=232' in oracle
assert 'oracle H16K1 C=21835 rollback=357 eligible=486' in oracle
assert np.array_equal(g[:, :3], [list(map(int, l.split()[1:])) for l in oracle if l.startswith('selected ')])
seq, tick, route = g[:, :3].T
n = np.bincount(seq)
assert len(n) == 192 and n.min() > 0 and n.sum() == 22016
for i in range(192):
    assert np.array_equal(tick[seq == i], np.arange(n[i]))
prev = np.where(tick == 0, -1, np.roll(route, 1))
width = np.where(tick == 0, 0, np.roll(g[:, 8], 1))
assert set(width) == {0,232} and np.all(prev[width > 0] == 0)
assert (prev == 1).sum() == 10761
assert manifest('../../frozen')['Flow0.cubin'] == manifest('../../../flow')['Flow0.cubin']
assert manifest('slots')['gp2_counter_l4.sio'] == manifest('../counter')['gp2_counter_l4.sio']

# Axis order is sequence, round, physical slot, GPU/wall.
obs = np.zeros((192, 24, 3, 2))
graph = np.zeros((22016, 12, 3))
order = np.zeros((192, 24), int)
plan = np.full((192, 24, 3, 3), -1, int)
with gzip.open('job.log.gz','rt') as f:
    header = []
    for line in f:
        if line.startswith('time '):
            i, k, r, s, a, gpu, wall = map(int,line.split()[1:])
            assert 0 <= i < 192 and 0 <= r < 24 and 0 <= s < 3 and n[i] == k
            assert not obs[i,r,s,0] and min(gpu,wall) > 0
            pos = order[i,r]
            expected, policy, kind = design(i,r,pos)
            assert (s,a) == (expected,policy)
            plan[i,r,s] = a,kind,pos
            order[i,r] += 1
            obs[i,r,s] = gpu,wall
        elif line.startswith('stage '):
            j,s,r,t0,t1,t2,t3 = map(int,line.split()[1:])
            assert 2 <= j < 22018 and 0 <= s < 3 and 12 <= r < 24
            assert 0 <= t0 <= t1 <= t2 < t3 and not graph[j-2,r-12,s]
            graph[j-2,r-12,s] = (t3-t2)/1000
        else:
            header.append(line.strip())
assert header[0] == 'JOB='+Path('jobid').read_text().strip() and 'NVIDIA L4' in header[2]
assert line.strip() == 'PASS'
assert [l for l in header if l.startswith('verified ')] == [f'verified {i}' for i in range(5)]
for s in range(3):
    assert f'resources {s} 8 128' in header
for name in ('../../frozen','../../data','slots'):
    assert all(header.count(k+': OK') == 1 for k in manifest(name))
assert np.all(order == 3) and np.all(obs > 0) and np.all(graph > 0)
assert np.array_equal(plan[:,:12],plan[:,12:])
plan = plan[:,:12]
perms = set(itertools.permutations(range(3)))
for block in plan:
    mixed = block[block[:,0,1] == 0]
    assert set(map(tuple,mixed[:,:,0])) == perms
    assert set(map(tuple,mixed[:,:,2])) == perms
    for a in range(3):
        assert (np.bincount(mixed[:,:,2][mixed[:,:,0] == a]) == 2).all()
    for c in (1,2):
        same = block[block[:,0,1] == c]
        assert same.shape[0] == 3 and (same[:,:,0] == c-1).all()
        assert np.all(np.sort(same[:,:,2],axis=0) == np.arange(3)[:,None])

rng = np.random.default_rng(52416)
w = np.ones((50001,192))
for family in range(6):
    w[1:,np.arange(192)%48//8 == family] = rng.multinomial(32,[1/32]*32,size=50000)


def pooled(data, mask):
    sums = np.zeros((192,)+data.shape[1:])
    np.add.at(sums,seq[mask],data[mask])
    count = w @ np.bincount(seq[mask],minlength=192)
    assert count.min() > 0
    return ((w @ sums.reshape(192,-1))/count[:,None]).reshape((-1,)+data.shape[1:])


def reduce_cells(data, schedule):
    # Two mixed replays per slot and policy, three per uniform control.
    mixed = np.empty((len(data),3,3))
    controls = np.empty((len(data),3,2))
    for s in range(3):
        actions, kinds = schedule[:,:,s,:2].transpose(2,0,1)
        for a in range(3):
            mixed[:,s,a] = data[:,:,s][(actions==a)&(kinds==0)].reshape(-1,2).mean(1)
        for c in (1,2):
            controls[:,s,c-1] = data[:,:,s][kinds==c].reshape(-1,3).mean(1)
    return mixed,controls


def contrasts(rows,scope,metric,labels,values):
    for name,y in zip(labels,values.T):
        rows.append([scope,metric,name,*ci(y)])
    for i,j in ((1,0),(2,0),(2,1)):
        rows.append([scope,metric,labels[i]+'-'+labels[j],*ci(values[:,i]-values[:,j])])


slots = ['s0','s1','s2']
columns = ['scope','metric','contrast','estimate','lo','hi']
rates = [columns]
times = obs[:,:12]/1000
for axis,metric in enumerate(('gpu','wall')):
    cells = np.stack([times[:,:,:,axis][(plan[:,:,:,0]==a)&(plan[:,:,:,1]==0)].reshape(192,6)
                      for a in range(3)],axis=2)
    for label,func in [('median',np.median),('mean',np.mean)]:
        durations = (w @ func(cells,axis=1))/(w@n)[:,None]
        contrasts(rates,label,metric+'_us',names,durations)
        contrasts(rates,label,metric+'_Mps',names,65536/durations)
wall,base = reduce_cells(times[:,:,:,1],plan)
for s in range(3):
    contrasts(rates,slots[s],'wall_us',names,(w @ wall[:,s,:])/(w@n)[:,None])
for c in range(2):
    contrasts(rates,names[c]+' only','wall_us',slots,(w @ base[:,:,c])/(w@n)[:,None])
save('rates',rates)

mixed,control = reduce_cells(graph,plan[seq])
rows = [columns]
for label,mask in [('prior_D',prev==1),('BB',(prev==0)&(route==0)),('BD',(prev==0)&(route==1)),
                   ('BB_selected',(width==232)&(route==0)),('BD_selected',(width==232)&(route==1)),
                   ('all',seq>=0)]:
    m = pooled(mixed,mask)
    ctrl = pooled(control,mask)
    contrasts(rows,label,'mixed_actions',names,m.mean(1))
    contrasts(rows,label,'mixed_slots',slots,m.mean(2))
    for c in range(2):
        contrasts(rows,label,names[c]+'_only',slots,ctrl[:,:,c])
    for s in range(3):
        contrasts(rows,label,slots[s],names,m[:,s,:])
    for a in range(3):
        contrasts(rows,label,names[a],slots,m[:,:,a])
    # Analog of the previous fixed assignment, and its reversal.
    original = m[:,1,1]-m[:,0,0]
    reverse = m[:,0,1]-m[:,1,0]
    for key,val in [('original',original),('reversed',reverse),('pair_slot',(original-reverse)/2),
                    ('pair_width',(original+reverse)/2),('uniform_slot',(ctrl[:,1]-ctrl[:,0]).mean(1))]:
        rows.append([label,'decomposition',key,*ci(val)])
save('events',rows)
print('PASS',len(n),n.sum(),obs[:,:,:,0].size,graph.size)

# Secondary wall-time check for the former Value (slot 2) vs W0 (slot 0)
# assignment. Each action-slot cell uses two mixed rounds per sequence.
z = (w @ wall.reshape(192,9)).reshape(-1,3,3)/(w@n)[:,None,None]
original = z[:,2,2] - z[:,0,0]
reverse = z[:,0,2] - z[:,2,0]
rows = [['contrast','us','lo','hi']]
for key,delta in [('original',original),('reversed',reverse),
                  ('slot_2_vs_0',(original-reverse)/2),
                  ('Value_vs_W0',(original+reverse)/2)]:
    rows.append([key,*ci(delta)])
save('value_swap',rows)
