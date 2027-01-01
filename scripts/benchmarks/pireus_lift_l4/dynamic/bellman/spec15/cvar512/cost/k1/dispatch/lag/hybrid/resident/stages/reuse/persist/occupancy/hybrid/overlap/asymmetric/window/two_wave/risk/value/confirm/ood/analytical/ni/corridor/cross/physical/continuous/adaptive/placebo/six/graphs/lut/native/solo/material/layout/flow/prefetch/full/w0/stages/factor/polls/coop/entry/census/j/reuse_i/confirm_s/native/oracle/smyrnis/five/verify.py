"""Validate the complete issued paths, then score the unpadded Run 2 only."""
import sys
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1])
def load(name,n):
    return np.fromfile(name,'<i8').reshape(-1,n)

data = load('bold.raw',292)
base = load(folder/'base.gpu',3).reshape(26,146,3)
for series,actual in zip(data,base):
    x,y = series[:145],series[1:146]
    den = 145*(x@x)-x.sum()**2
    slope = 145*(x@y)-x.sum()*y.sum()
    intercept = y.sum()*(x@x)-x.sum()*(x@y)
    lag = series[145:291]
    assert den>0
    np.testing.assert_array_equal(actual,np.column_stack((lag,slope*lag+intercept,np.full(146,den))))
pred = [base[:,:,0],base[:,:,1]/base[:,:,2]]
bank = load('bank',409)
ids = np.r_[21835:21861,np.flatnonzero(bank[:21835,128]<0)]
assert len(ids)==383
for arm in ('fixed','k1','cal'):
    cpu = bank[ids].copy() if arm=='k1' else load(arm+'.cpu',409)
    if arm=='k1':
        cpu[:,408] = load('eligibility',1)[ids,0]
    raw = load(folder/(arm+'.gpu'),384*312).ravel()
    row = raw[:384*32].reshape(384,32)[:-1]
    trace = raw[384*32:].reshape(384,280)[:-1]
    state = load(folder/(arm+'.state'),17)[:-1]
    np.testing.assert_array_equal(state,cpu[:,97:114])
    np.testing.assert_array_equal(trace,cpu[:,129:])
    ref = cpu[:,97:129].copy()
    if arm=='fixed':
        # Fixed16's CPU event code 3 denotes the PTX refit at age 16.
        ref[ref[:,25]==3,25]=16
        saved,shadow = state,trace
    np.testing.assert_array_equal(row,ref)
    rollback = row[:,31]<0
    assert rollback[26:].sum()==(0 if arm=='fixed' else 357)
    np.testing.assert_array_equal(state[rollback],saved[rollback])
    keep = np.r_[0:39,40:274]
    np.testing.assert_array_equal(trace[rollback][:,keep],shadow[rollback][:,keep])
    pred.append(trace[:26,24:170])
    print(arm,'eligible, rollback, positive controls',int(trace[:26,279].sum()),
          int(rollback[:26].sum()),int(rollback[26:].sum()))
cases = load('cases',409)[:26]
recalls = opportunities = 0
for c,series in zip(cases,data):
    y = series[146:]
    losses = []
    for k,j,n,s in c[:8].reshape(2,4):
        r = (16*y[2:]-k*y[1:-1]-j*y[:-2])**2
        if n and r[:6].sum()<=6144*s:
            losses.append((r[:6].sum(),len(losses),r[6:13].sum(),s))
        else:
            losses.append((np.inf,len(losses),0,0))
    loss,slot,held,var = min(losses)
    if np.isfinite(loss) and slot!=c[8]:
        recalls+=1
        opportunities+=int(held>8192*var)
print('recall, pass age-15 prefilter, threshold min/max',recalls,opportunities,cases[:,408].min(),cases[:,408].max())
mse = np.mean(((np.array(pred)-data[:,146:])/128)**2,axis=2)
idx = np.random.default_rng(59273).integers(26,size=(50000,26))
r = np.sqrt(np.column_stack((mse.mean(1),mse[:,idx].mean(2))))
def ci(v):
    return ' '.join(f'{f:.8f}' for f in [v[0],*np.percentile(v[1:],[2.5,97.5])])
for i,name in enumerate(('last','AR','fixed','k1','cal')):
    print(name,'RMSE',ci(r[i]),'delta AR',ci(r[i]-r[1]),'gain % AR',ci(100*(1-r[i]/r[1])),
          'wins AR',int((mse[i]<mse[1]).sum()))
print('gain % last',ci(100*(1-r[3]/r[0])))
print('AR gain % last',ci(100*(1-r[1]/r[0])))
print('remaining share %',ci(100*(r[1]-r[3])/(r[0]-r[3])))
print('single active profile',int(((cases[:,2]>0)&(cases[:,6]==0)&(cases[:,8]==0)).sum()))
print('delta last',ci(r[3]-r[0]))
for i in (3,4):
    print('forecast differences vs Fixed16',int(np.count_nonzero(pred[i]!=pred[2])))
