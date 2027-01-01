"""Audit before scoring. Never score the padded suffix or GPU duplicates."""
import sys
from pathlib import Path
import numpy as np

gpu = Path(sys.argv[1])
eq = np.testing.assert_array_equal
def read(path,n):
    return np.fromfile(path,'<i8').reshape(-1,n)

obs = read('bold.raw',292)[:,146:]
innov = read('innov',292)[:,146:]
ar = read(gpu/'ar.gpu',2)[:,1].reshape(26,146)
eq(ar,read('ar.cpu',146))
base = ar.view('<f8')
eq(innov,np.rint(obs-base))
bank = read('warm',409)
inputs = read(gpu/'inputs.gpu',409)
bank.view('<i2')[:,70:216] = innov
eq(inputs,bank)
scalar = read(gpu/'scalar.gpu',146)
s = bank[:,408]
for t in range(146):
    eq(scalar[:,t],s)
    s = (7*s+innov[:,t]+4)>>3
corr = [np.zeros_like(obs),scalar]
for arm in ('fixed','gated'):
    ref = read(arm+'.cpu',297)[np.arange(384)%26]
    state = read(gpu/(arm+'.state'),17)
    raw = np.fromfile(gpu/(arm+'.gpu'),'<i8')
    trace = raw[384*32:].reshape(384,280)
    eq(state,ref[:,:17])
    eq(trace,ref[:,17:])
    corr.append(trace[:26,24:170])

full_audit = read(gpu/'audit.gpu',12).reshape(26,250,12)
audit = full_audit[:,:146]
evidence = np.zeros(26,dtype=np.int64)
cap = np.maximum(16,bank[:,14]>>6)
for t,step in enumerate(audit.transpose(1,0,2)):
    fast,vel,ema = step[:,:3].T
    eq(step[:,9],evidence)
    candidate = step[:,10]
    eq(corr[3][:,t],np.where(evidence>0,candidate,0))
    err = innov[:,t]-candidate
    gain = innov[:,t]**2-err**2
    rollback = (evidence>0)&(gain<0)
    eq(step[:,11],rollback)
    lim = np.clip(3*ema//256,4,128)
    nv = np.where(abs(err)<=lim,(err+8)>>4,(err+4*vel+4)>>3)
    ne = (63*ema+256*np.minimum(cap,abs(err))+32)>>6
    eq(step[:,3:6],np.column_stack((fast+vel+nv,nv,ne)))
    eq(step[:,6:9],np.where(rollback[:,None],step[:,:3],step[:,3:6]))
    eq(step[:,6:9],full_audit[:,t+1,:3])
    evidence = (7*evidence>>3)+gain
opened = audit[:,:,9]>0
undo = audit[:,:,11].astype(bool)
assert undo.any()
print('open, nonzero issued, rollback, subjects, changed proposals restored',
      opened.sum(),np.count_nonzero(corr[3]),undo.sum(),undo.any(1).sum(),
      np.any(audit[:,:,3:6]!=audit[:,:,:3],axis=2)[undo].sum())
forecasts = base+np.array(corr)
eq(read(gpu/"forecast.gpu",4).T.reshape(4,26,146),forecasts.view("<i8"))
mse = np.mean(((forecasts-obs)/128)**2,axis=2)
idx = np.random.default_rng(59273).integers(26,size=(50000,26))
r = np.sqrt(np.column_stack((mse.mean(1),mse[:,idx].mean(2))))
def ci(v):
    return ' '.join(f'{x:.8f}' for x in (v[0],*np.percentile(v[1:],[2.5,97.5])))
for i,name in enumerate(('ar2','scalar','fixed','gated')):
    print(name,'RMSE',ci(r[i]),'delta AR2',ci(r[i]-r[0]),'gain %',ci(100*(1-r[i]/r[0])),
          'wins',int((mse[i]<mse[0]).sum()))
for j in (1,2):
    print('gate vs',j,'delta',ci(r[3]-r[j]),'gain %',ci(100*(1-r[3]/r[j])))
# MSE change = correction energy minus twice residual alignment.
for i in (1,2,3):
    residual = (obs-base)/128
    c = corr[i]/128
    print('energy, twice alignment, delta MSE',i,np.mean(c*c),2*np.mean(c*residual),
          mse[i].mean()-mse[0].mean())
