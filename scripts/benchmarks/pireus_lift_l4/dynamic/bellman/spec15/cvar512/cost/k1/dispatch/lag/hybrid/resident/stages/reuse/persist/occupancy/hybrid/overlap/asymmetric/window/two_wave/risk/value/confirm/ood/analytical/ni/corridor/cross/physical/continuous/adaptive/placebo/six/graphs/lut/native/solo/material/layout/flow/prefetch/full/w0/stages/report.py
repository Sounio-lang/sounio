"""Run in the archived stages directory. All time contrasts are paired."""
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

routes = ['BB','BD','DB','DD','startB','startD','all']
policies = ['W0','forceB','forceD']
fields = ['graph','map','instrumented','overhead','setup','probe','queues',
          'persistentB','startD','join','retryB','retryD','finishD','boundary']


def load(panel):
    p = Path(str(panel))
    src = Path('..')/p
    job = (p/'jobid').read_text().strip()
    log = gzip.decompress((p/'job.log.gz').read_bytes()).decode().splitlines()
    assert log[0]=='JOB='+job and 'NVIDIA L4' in log[2] and log[-1]=='PASS'
    assert [l for l in log if l.startswith('verified ')]==[f'verified {i}' for i in range(5)]
    for i in range(6):
        assert log.count(f'resources {i} 8 128')==1
    ok = {l.split(':')[0] for l in log if l.endswith(': OK')}
    for path in (Path('stages.sha'),Path('../frozen.sha'),src/'panel.sha',src/'data.sha'):
        for line in path.read_text().splitlines():
            assert line.split()[1] in ok
    raw = gzip.decompress((src/'groups.gz').read_bytes())
    assert sha256(raw).hexdigest()+'  groups' in (src/'data.sha').read_text()
    g = np.frombuffer(raw,dtype='<u8').reshape(22018,7)[2:].astype(int)
    seq,tick,r = g[:,:3].T
    counts = np.bincount(seq)
    assert len(counts)==192 and counts.sum()==22016
    key = 2*np.where(tick==0,2,np.roll(r,1))+r
    t = np.zeros((192,3,6,2))
    ev = np.zeros((2,len(g),6,2))
    trace = np.zeros((2,len(g),3,14),dtype=np.int64)
    it = 0
    for l in log:
        if l.startswith('time '):
            i,n,rep,arm,gpu,wall = map(int,l.split()[1:])
            assert n==counts[i] and rep==it//6%3 and not t[i,rep,arm,0]
            assert arm==(i+(5-it%6 if rep==1 else it%6))%6
            t[i,rep,arm] = gpu,wall
            it+=1
        if l.startswith('stage '):
            rep,j,a,x,y,z,end,*marks = map(int,l.split()[1:])
            assert 2<=j<22018 and 0<=x<=y<=z<end and not ev[rep,j-2,a,1]
            ev[rep,j-2,a] = y-x,end-z
            if a>=3:
                trace[rep,j-2,a-3] = marks
            else:
                assert not marks
    assert np.all(t>0) and np.all(ev[:,:,:,1]>0)
    for i,current in enumerate([r,np.zeros_like(r),np.ones_like(r)]):
        prev = np.where(tick==0,0,np.roll(current,1))
        guard = np.stack((prev,current,np.where(prev==current,2,current),np.zeros_like(r)),1)
        assert np.all(trace[:,:,i,10:]==guard)
    assert np.all(trace[...,0]==0)
    for order in ([0,1,3,4,5,6,7,8,9],[1,2,6]):
        assert np.all(np.diff(trace[...,order],axis=-1)>=0)
    event = ev.mean(0)/1000
    plain = event[:,:3,1]
    marked = event[:,3:,1]
    a = trace.mean(0)/1000
    diffs = [a[...,j]-a[...,i] for i,j in [(0,1),(1,2),(1,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,9)]]
    obs = np.stack([plain,event[:,:3,0],marked,marked-plain,*diffs,marked-a[...,9]],2)
    assert np.allclose(obs[:,:,[4,*range(6,14)]].sum(2),marked)
    return job, seq, key, obs, t[:,2,:,1]/1000


def save(name,rows):
    with open(name+'.csv','w') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)


def stats(records):
    # Sum each sequence within natural transition. No selection on forced routes.
    totals = np.zeros((5,192,len(routes),1+3*len(fields)))
    chain = []
    jobs = [['job','source','DB','persistentB','retryB','forcedB_persistent','DB_excess']]
    for panel,(job,seq,key,obs,wall) in enumerate(records):
        chain.append(wall)
        data = np.column_stack([np.ones(len(seq)),obs.reshape(len(seq),-1)])
        np.add.at(totals[panel],(seq,key),data)
        totals[panel,:,-1] = totals[panel,:,:-1].sum(1)
        q = obs[key==2].mean(0)
        jobs.append([job,Path(f'../{panel}/jobid').read_text().strip(),sum(key==2),
                     *np.round([q[0,7],q[0,10],q[1,7],q[0,0]-q[1,0]],6)])
    assert len(set(x[0] for x in jobs[1:]))==5
    save('jobs',jobs)
    source = np.column_stack((totals.reshape(960,-1),np.stack(chain).reshape(960,6)))
    rng = np.random.default_rng(54536)
    draws = rng.integers(0,5,(50000,5))
    sums = np.empty((50001,source.shape[1]))
    sums[0] = source.sum(0)
    for start in range(0,50000,500):
        idx = np.empty((500,5,192),int)
        for family in range(6):
            keys = np.flatnonzero(np.arange(192)%48//8==family)
            idx[:,:,keys] = rng.choice(keys,(500,5,32))
        idx += 192*draws[start:start+500,:,None] + 960*np.arange(500)[:,None,None]
        weights = np.bincount(idx.ravel(),minlength=500*960).reshape(500,960)
        sums[start+1:start+501] = weights@source
    groups = sums[:,:-6].reshape(50001,len(routes),-1)
    def ci(x):
        return list(np.round([x[0],*np.percentile(x[1:],[2.5,97.5])],6))
    stages = [['transition','count','policy','metric_us','estimate','lo','hi']]
    pairs = [['transition','contrast_us','estimate','lo','hi']]
    for i,label in enumerate(routes):
        count = groups[:,i,0]
        assert np.all(count>0)
        times = (groups[:,i,1:]/count[:,None]).reshape(50001,3,-1)
        for j,policy in enumerate(policies):
            for k,metric in enumerate(fields):
                stages.append([label,int(count[0]),policy,metric,*ci(times[:,j,k])])
        w,b,d = times.transpose(1,2,0)
        for name,x in dict(graph_W0_B=w[0]-b[0],graph_W0_D=w[0]-d[0],graph_B_D=b[0]-d[0],
                           marked_W0_B=w[2]-b[2],overhead_W0_B=w[3]-b[3],
                           persistent_W0_D=w[7]-d[7],retry_W0_B=w[10]-b[10],
                           retry_W0_persistent_B=w[10]-b[7],
                           B_calls_W0_B=w[7]+w[10]-b[7]-b[10],
                           startD_W0_B=w[8]-b[8],join_W0_B=w[9]-b[9],
                           contribution_W0_B=(w[0]-b[0])*count/groups[:,-1,0]).items():
            pairs.append([label,name,*ci(x)])
    save('stages',stages)
    save('contrasts',pairs)
    rows = [['policy','metric','estimate','lo','hi']]
    wall = sums[:,-6:]/groups[:,[-1],0]
    for i,name in enumerate(policies):
        for metric,x in [('us',wall[:,i]),('Mps',65536/wall[:,i]),
                         ('marker_overhead_us',wall[:,i+3]-wall[:,i])]:
            rows.append([name,metric,*ci(x)])
    save('chain',rows)


if __name__=='__main__':
    stats([load(i) for i in range(5)])
