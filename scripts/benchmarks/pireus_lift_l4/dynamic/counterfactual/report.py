"""Audit matched L4 branches, then estimate uncertainty by resampling streams."""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

rng = np.random.default_rng(41807)
ages = np.arange(10,17)
names = ['A','B','C','D','Gram','Dense']
manifest = Path(__file__).with_name('manifest.txt').read_text().splitlines()
blocks = set()
for panel in range(16):
    for n,lanes in [(250,256),(4000,250)]:
        for noise in range(2):
            for lane in range(lanes):
                seed = 7471104+panel*1048576+noise*512+256*(n==250)+lane
                for j in range(1+(n==4000)):
                    b = seed%32+320*(seed//32)+32*j
                    assert b not in blocks
                    blocks.add(b)
assert len(blocks)==16*1512


def load(label,first):
    lines = Path(label+'.log').read_text().splitlines()
    assert 'NVIDIA L4' in lines[2] and lines[3:12]==manifest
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
            clones = []
            passed = False
        if l.endswith('  table'):
            tables.add(l.split()[0])
        if l.startswith('CLONE_PASS'):
            clones.append(tuple(map(int,l.split()[1:])))
        if l=='DYNAMIC_PASS':
            assert clones==[(g,p) for g in (14,18) for p in range(68,80)]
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
    assert x.shape==(8096,63)
    print(lines[0],label,len(x),'events verified')
    return x


def parse(x):
    pol = x[:,7:19].reshape(-1,6,2)
    f = x[:,19:61].reshape(-1,7,6)
    return pol[:,:,0],pol[:,:,1],f


def sweep(x):
    tag,score,f = parse(x)
    tr,det = f[:,:,4],f[:,:,5]
    assert np.all(tr>0) and np.all(det>=0) and np.all(4*det<=tr**2)
    rho = 4*det/tr**2
    crossing = tag[:,5]
    feasible = ages>=crossing[:,None]
    assert np.all((crossing>=10)&(crossing<=16))
    assert np.all(f[:,:,0]==ages)
    assert np.all(score[:,0]==f[:,-1,1])
    assert np.all(tag[:,0]==3)
    assert np.all(f[:,:,2]<=f[:,:,3]) and np.all(f[:,:,3]<=f[:,:,1])
    assert np.all(f[:,-1,2]==f[:,-1,3])
    ix = np.arange(len(x))
    for k in (1,2,3,4,5):
        t = np.minimum(tag[:,k],16)
        assert np.all(t>=crossing)
        if k!=3:
            assert np.all(score[:,k]==f[ix,t-10,1])
    # Integer comparison, exact even at threshold ties.
    tests = []
    for j in range(9):
        eligible = feasible & (tr>=32*x[:,6,None]) & (32*det>=j*tr**2)
        eligible[:,-1] = True
        t = eligible.argmax(axis=1)
        tests.append(f[ix,t,1])
        if j==4:
            assert np.array_equal(t+10,np.minimum(tag[:,4],16))
            assert np.array_equal(tests[-1],score[:,4])
    return rho,feasible,np.stack(tests,axis=1)


def select(x):
    tag,_,_ = parse(x)
    subset = x[(x[:,5]==288)&(tag[:,0]==3)]
    scores = sweep(subset)[2].sum(axis=0)
    return min(range(9),key=lambda j:(scores[j],abs(j-4)))


dev = load('dev',8)
selected = select(dev)
print('Development threshold',selected/8)
if '--dev' in sys.argv:
    sys.exit()
test = load('test',12)
data = np.vstack((dev,test))
assert len(np.unique(data[:,1]))==8096


def save(name,cols,rows):
    with open(name+'.csv','w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(cols.split())
        w.writerows(rows)


def weights(n):
    return rng.multinomial(n,np.full(n,1/n),size=10000).astype(float)/n


def interval(est,replicas):
    return [est,*np.nanpercentile(replicas,[2.5,97.5])]


def mean_ci(y,w):
    return interval(y.mean(),w@y)


def pooled(y):
    return np.sqrt(y.mean()/250)


def gain_ci(a,b,w):
    return interval(100*(1-pooled(b)/pooled(a)),100*(1-np.sqrt((w@b)/(w@a))))


def center(x):
    return x-x.mean(axis=1,keepdims=True)


def association(rho,rmse,w):
    # Within-stream Spearman, with average ranks for ties.
    a,b = [center(rankdata(z,axis=1)) for z in (rho,rmse)]
    den = np.sqrt((a*a).sum(1)*(b*b).sum(1))
    use = den>0
    corr = (a[use]*b[use]).sum(1)/den[use]
    mass = w[:,use].sum(1)
    rank = interval(corr.mean(),(w[:,use]@corr)/np.where(mass>0,mass,np.nan))
    # Re-estimate the age effects in every paired bootstrap replicate.
    assert np.all(rmse>0)
    a,b = center(rho),center(np.log(rmse))
    def residual_corr(m):
        x,y = m@a,m@b
        ab = m@(a*b).sum(1)-(x*y).sum(1)
        aa = m@(a*a).sum(1)-(x*x).sum(1)
        bb = m@(b*b).sum(1)-(y*y).sum(1)
        den = np.sqrt(np.maximum(aa,0)*np.maximum(bb,0))
        return np.divide(ab,den,out=np.full_like(ab,np.nan),where=den>0)
    adj = interval(residual_corr(np.full((1,len(a)),1/len(a)))[0],residual_corr(w))
    return [len(corr),*rank,*adj]


assoc,regret,threshold,contrasts,counts,timing = [],[],[],[],[],[]
for event,window in [('C',288),('B',224)]:
    x = data[data[:,5]==window]
    tag,score,f = parse(x)
    switched = f[:,0,0]==10
    crossed = tag[:,0]==3
    assert np.all(~crossed|switched)
    assert np.all(score[~crossed]==score[~crossed,:1])
    assert np.all(f[switched,:,0]==ages)
    assert np.all(f[switched,:,4]>0)
    counts.append([event,len(x),sum(switched),sum(crossed)])
    for pop,mask in [('crossed',crossed),('switch',switched),('test_crossed',crossed&(x[:,0]>=12))]:
        if mask.sum()<3:
            continue
        z = f[mask]
        rho = 4*z[:,:,5]/z[:,:,4]**2
        w = weights(len(z))
        for end,errors in [('post',np.sqrt((z[:,:,1]-z[:,:,2])/(250-ages))),
                           ('common',np.sqrt((z[:,:,1]-z[:,:,3])/234))]:
            assoc.append([event,pop,end,len(z),*association(rho,errors,w)])
    for part,mask in [('all',crossed),('dev',crossed&(x[:,0]<12)),('test',crossed&(x[:,0]>=12))]:
        y = x[mask]
        if len(y)<2:
            continue
        tags,s,forks = parse(y)
        rho,eligible,grid = sweep(y)
        sf = forks[:,:,1]
        w = weights(len(y))
        best = sf.min(1)
        allowed = np.where(eligible,sf,np.iinfo(np.int64).max).min(1)
        for j in range(9):
            threshold.append([event,part,len(y),j/8,pooled(grid[:,j]),*gain_ci(s[:,0],grid[:,j],w)])
        for label,col in list(zip(names,s.T))+[('Selected',grid[:,selected]),('Oracle',best),('Feasible',allowed)]:
            error = np.sqrt(col/250)
            regret.append([event,part,label,len(y),pooled(col),*mean_ci(error-np.sqrt(best/250),w),
                           *mean_ci(error-np.sqrt(allowed/250),w),sum(col==best)])
        for label,col in [('Gram',s[:,4]),('Selected',grid[:,selected])]:
            for j in (0,5,4):
                contrasts.append([event,part,label,names[j],len(y),*gain_ci(s[:,j],col,w),
                                  sum(col<s[:,j]),sum(col==s[:,j]),sum(col>s[:,j])])
        if part=='all':
            for i,t in enumerate(ages):
                timing.append([event,t,pooled(sf[:,i]),rho[:,i].mean(),sum(sf[:,i]==best),
                               np.mean(np.sqrt(sf[:,i]/250)-np.sqrt(best/250))])
save('counts','event total switched crossed',counts)
save('association','event population horizon n ranked spearman lo hi adjusted adj_lo adj_hi',assoc)
save('regret','event split policy n pooled mean_regret lo hi feasible_regret feasible_lo feasible_hi optimal',regret)
save('threshold','event split n rho pooled gain_vs_A lo hi',threshold)
save('contrasts','event split candidate reference n gain_pct lo hi wins ties losses',contrasts)
save('ages','event age pooled mean_rho optimal_including_ties mean_regret',timing)
print('PASS',counts)

# Exploratory held-out prediction. Do not supply the regressor with the
# trajectory mean, the future or the realized decision time.
forecast = []
for event,window in [('C',288),('B',224)]:
    x = data[data[:,5]==window]
    tag,score,f = parse(x)
    for pop,mask in [('crossed',tag[:,0]==3),('switch',f[:,0,0]==10)]:
        z = f[mask]
        train = x[mask,0]<12
        if min(train.sum(),(~train).sum())<30:
            continue
        rho = 4*z[:,:,5]/z[:,:,4]**2
        # Seven age indicators and known stimulus design variables.
        design = np.column_stack((np.tile(np.eye(7),(len(z),1)),
                                  np.repeat(np.column_stack((x[mask,2]==250,x[mask,3],
                                                            np.log2(x[mask,4]/64))),7,axis=0)))
        expanded = np.column_stack((design,rho.ravel()))
        fit = np.repeat(train,7)
        w = weights((~train).sum())
        for horizon,errors in [('post',np.sqrt((z[:,:,1]-z[:,:,2])/(250-ages))),
                               ('common',np.sqrt((z[:,:,1]-z[:,:,3])/234))]:
            target = np.log(errors.ravel())
            losses = []
            for X in [design,expanded]:
                beta = np.linalg.lstsq(X[fit],target[fit],rcond=None)[0]
                residual = target[~fit]-X[~fit]@beta
                losses.append((residual.reshape(-1,7)**2).mean(1))
            forecast.append([event,pop,horizon,int(train.sum()),int((~train).sum()),beta[-1],
                             *(np.sqrt(v.mean()) for v in losses),*gain_ci(*losses,w)])
save('forecast','event population horizon train test beta_rho base_log_error gram_log_error gain_pct lo hi',forecast)

overall = []
for event,window in [('C',288),('B',224)]:
    tag,score,f = parse(data[data[:,5]==window])
    for label,col in zip(names,score.T):
        overall.append([event,label,len(col),pooled(col)])
save('overall','event policy n pooled',overall)
