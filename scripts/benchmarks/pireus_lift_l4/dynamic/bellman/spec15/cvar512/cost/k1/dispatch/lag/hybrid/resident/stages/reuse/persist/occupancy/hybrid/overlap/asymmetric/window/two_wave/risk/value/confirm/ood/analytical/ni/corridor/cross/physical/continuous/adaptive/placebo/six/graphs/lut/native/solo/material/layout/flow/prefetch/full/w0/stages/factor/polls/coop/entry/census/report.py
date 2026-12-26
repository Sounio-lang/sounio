"""Paired W0 W32 poll census analysis. Run in the archived receipt."""
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

routes = ['BB','BD','DB','DD','startB','startD','all']
arms = "NAIR"


def load(panel):
    p = Path(str(panel))
    src = Path("../../../../../..")/p
    job = (p/'jobid').read_text().strip()
    log = gzip.decompress((p/'job.log.gz').read_bytes()).decode().splitlines()
    assert log[0]=='JOB='+job and 'NVIDIA L4' in log[2] and log[-1]=='PASS'
    assert [l for l in log if l.startswith('verified ')]==[f'verified {i}' for i in range(6)]
    assert log.count(f"cohort {panel}")==1
    for i in range(4):
        assert log.count(f'resources {i} 8 128')==1
    ok = {l.split(':')[0] for l in log if l.endswith(': OK')}
    for path in (Path('census.sha'),Path('../../../../../../frozen.sha'),src/'panel.sha',src/'data.sha'):
        for line in path.read_text().splitlines():
            assert line.split()[1] in ok
    raw = gzip.decompress((src/'groups.gz').read_bytes())
    assert sha256(raw).hexdigest()+'  groups' in (src/'data.sha').read_text()
    g = np.frombuffer(raw,dtype='<u8').reshape(22018,7)[2:].astype(int)
    seq,tick,r = g[:,:3].T
    counts = np.bincount(seq)
    schedule = seq[tick==0]
    assert np.array_equal(np.sort(schedule),np.arange(192))
    assert len(counts)==192 and counts.sum()==22016
    key = 2*np.where(tick==0,2,np.roll(r,1))+r
    t = np.zeros((192,4,5,2))
    ev = np.zeros((2,len(g),5))
    polls = np.zeros((len(g),20),dtype=np.int64)
    it = 0
    order = [0,1,3,2]
    for l in log:
        if l.startswith('time '):
            i,n,rep,arm,gpu,wall = map(int,l.split()[1:])
            if it>=192*16:
                assert i==schedule[it-192*16] and rep==0 and arm==4
            else:
                assert i==schedule[it//16] and rep==it//4%4
                assert arm==(i//4+panel+order[3-it%4 if rep%2 else it%4])%4
            assert n==counts[i] and not t[i,rep,arm,0]
            t[i,rep,arm] = gpu,wall
            it+=1
        if l.startswith('stage '):
            rep,j,a,x,y,z,end = map(int,l.split()[1:])
            assert 2<=j<22018 and 0<=x<=y<=z<end and not ev[rep,j-2,a]
            assert seq[j-2]==i and rep in (0,1) and a==arm
            ev[rep,j-2,a] = end-z
        if l.startswith('poll '):
            j,*row = map(int,l.split()[1:])
            assert len(row)==20 and not polls[j-2,4:].any()
            assert row[0]==r[j-2] and key[j-2] in (2,3) and seq[j-2]==i
            polls[j-2]=row
    assert it==192*17 and np.all(t[:,:,:4]>0) and np.all(t[:,0,4]>0)
    assert np.all(ev[:,:,:4]>0) and np.all(ev[0,:,4]>0)
    mask = (key==2)|(key==3)
    q = polls[mask]
    assert np.all(q[:,4:9].sum(1)==2048) and np.all(q[:,9:14].sum(1)==65536)
    assert np.all(q[:,4]*32==q[:,9])
    assert np.all((q[:,19]>=2048)&(q[:,19]<=8192))
    assert np.all((q[:,1]>=0)&(q[:,2]>=0)&(q[:,3]>=0))
    assert np.all(q[:,19]>=q[:,4:9]@[1,2,3,4,4])
    assert np.all((q[:,18]!=0)|(q[:,4:9]*32==q[:,9:14]).all(1))
    totals = np.zeros((192,len(routes),6))
    np.add.at(totals,(seq,key),np.column_stack([np.ones(len(g)),ev[:,:,:4].mean(0)/1000,ev[0,:,4]/1000]))
    totals[:,-1] = totals[:,:-1].sum(1)
    return job,totals,t[:,2:,:4].mean(1)/1000,q


def save(name,rows):
    with open(name+'.csv','w') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)


def bootstrap(source):
    rng = np.random.default_rng(56662)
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
    return sums


def ci(x):
    return list(np.round([x[0],*np.percentile(x[1:],[2.5,97.5])],6))


def report():
    jobs = [['job','source','arm','DD_us','DB_us','wall_Mps']]
    source = []
    traces = []
    for panel in range(5):
        job,totals,chain,q = load(panel)
        traces.append(q)
        source.append(np.column_stack([totals.reshape(192,-1),chain.reshape(192,-1)]))
        t = totals.sum(0)
        for i,name in enumerate(arms):
            jobs.append([job,Path(f'../../../../../../{panel}/jobid').read_text().strip(),name,
                         *np.round([t[3,i+1]/t[3,0],t[2,i+1]/t[2,0],
                                    65536*t[-1,0]/chain[:,i,1].sum()],6)])
    assert len(set(row[0] for row in jobs[1:]))==5
    save('jobs',jobs)
    sums = bootstrap(np.vstack(source))
    groups = sums[:,:-8].reshape(50001,len(routes),6)
    chain = sums[:,-8:].reshape(50001,4,2)/groups[:,[-1],0,None]
    results = [['metric','batches','arm','estimate','lo','hi']]
    changes = [['metric','contrast','estimate','lo','hi']]
    def record(metric,count,x,sign):
        for i,name in enumerate(arms):
            results.append([metric,int(count),name,*ci(x[:,i])])
        for j in range(1,4):
            for k in range(j):
                delta = sign*(x[:,j]-x[:,k])
                contrast = arms[j]+'_'+arms[k]
                changes.append([metric,contrast,*ci(delta)])
                if metric.endswith('_Mps'):
                    changes.append([metric[:-3]+'pct',contrast,*ci(100*delta/x[:,k])])

    for i,label in enumerate(routes):
        count = groups[:,i,0]
        assert np.all(count>0)
        record(label+'_us',count[0],groups[:,i,1:5]/count[:,None],-1)
        if label in ('DD','DB'):
            n,a,initial,repeat,diag = (groups[:,i,1:]/count[:,None]).T
            for tag,x in dict(entry_first=initial-n,extra_after_entry=a-initial,
                              extra_first=repeat-n,entry_after_extra=a-repeat,
                              interaction=a-initial-repeat+n,diagnostic=diag-a).items():
                changes.append([label+'_cost_us',tag,*ci(x)])
            results.append([label+'_us',int(count[0]),'trace',*ci(diag)])
    for i,name in enumerate(['gpu','wall']):
        us = chain[:,:,i]
        record(name+'_us',groups[0,-1,0],us,-1)
        record(name+'_Mps',groups[0,-1,0],65536/us,1)

    db,dd = (groups[:,i,1:5]/groups[:,i,:1] for i in [2,3])
    gain = db[:,0]-db[:,1]
    penalty = dd[:,1]-dd[:,0]
    assert np.all(gain>0) and np.all(penalty>0)
    for j in range(2,4):
        changes.append(['DB_retained_pct',arms[j],*ci(100*(db[:,0]-db[:,j])/gain)])
        changes.append(['DD_recovered_pct',arms[j],*ci(100*(dd[:,1]-dd[:,j])/penalty)])
    summarize(traces)
    save('rates',results)
    save('contrasts',changes)


def summarize(traces):
    rows = [['panel','route','metric','value']]
    for panel,q in enumerate([*traces,np.vstack(traces)]):
        for code,label in [(0,'DB'),(1,'DD'),(2,'both')]:
            x = q if code==2 else q[q[:,0]==code]
            warp = x[:,4:9].sum(0)
            lane = x[:,9:14].sum(0)
            n = warp.sum()
            observed = n-warp[4]
            elapsed = x[:,14:18].sum(1)
            # Timestamps bracket the publisher's release sequence.
            first = x[x[:,8]<2048]
            metrics = dict(batches=len(x),warps=n,entry_B=x[x[:,0]==0,4].sum(),
                           entry_D=x[x[:,0]==1,4].sum(),pending=n-warp[0],
                           mixed=x[:,18].sum(),warp_polls=x[:,19].sum(),
                           lane_acquires=n+lane@[0,1,2,3,3],
                           pre_mean_us=elapsed.sum()/observed/1000,
                           post_mean_us=(elapsed-(2048-x[:,8])*x[:,1]).sum()/observed/1000,
                           entirely_censored=len(x)-len(first))
            metrics['acquires_per_warp']=metrics['lane_acquires']/n
            metrics['polls_per_warp']=metrics['warp_polls']/n
            for j,stage in enumerate(['entry','4','8','16','unconfirmed']):
                metrics['warp_'+stage]=warp[j]
                metrics['lane_'+stage]=lane[j]
                if j<4 and warp[j]:
                    metrics[stage+'_post_us']=(x[:,14+j]-x[:,4+j]*x[:,1]).sum()/warp[j]/1000
            for tag,ns in [('release_span',x[:,1]),('first_pre',first[:,2]),
                           ('first_post',first[:,2]-first[:,1]),('last_post',first[:,3]-first[:,1])]:
                for pct in (5,50,95,99):
                    metrics[f'{tag}_p{pct}_us']=np.percentile(ns,pct)/1000
            for k,v in metrics.items():
                rows.append([panel if panel<5 else 'all',label,k,round(v,7)])
    save('observations',rows)


if __name__=='__main__':
    report()
