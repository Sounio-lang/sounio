"""Verify the unscaled replay, then check all output words and gain paths."""
from pathlib import Path
import subprocess
import sys
import numpy as np

gpu = Path(sys.argv[1])
parent = Path(__file__).resolve().parents[1]/'residual'
subprocess.run([sys.executable,parent/'verify.py',gpu],check=True,
               stdout=subprocess.DEVNULL)
def read(path,n):
    return np.fromfile(path,'<i8').reshape(-1,n)

obs = read('bold.raw',292)[:,146:]
innov = read('innov',292)
ar = read('ar.cpu',146).view('<f8')
scalar = read(gpu/'scalar.gpu',146)
train = read('proposals',114)
n0 = (train*innov[:,32:146]).sum(1)
d0 = (train*train).sum(1)
def path(c):
    # Exclusive prefix sums are independent of the PTX streaming loop.
    n = n0[:,None]+np.cumsum(c*innov[:,146:],axis=1)-c*innov[:,146:]
    d = d0[:,None]+np.cumsum(c*c,axis=1)-c*c
    return np.clip(n/np.maximum(1,d),0,1)
fixed,gated = (read(arm+'.cpu',297)[:,41:187] for arm in ('fixed','gated'))
e,f = path(fixed),path(gated)
d = np.broadcast_to(e[:,:1],e.shape)
reference = np.stack([ar,ar+scalar,ar+0.25*fixed,ar+d*fixed,ar+e*fixed,
                      ar+f*gated,d,e,f],axis=-1)
actual = read(gpu/'six.gpu',9).reshape(26,146,9)
np.testing.assert_array_equal(actual,reference.view('<i8'))
pred = actual.view('<f8')[:,:,:6]
assert np.isfinite(pred).all()
mse = (((pred-obs[:,:,None])/128)**2).mean(1).T
idx = np.random.default_rng(59273).integers(26,size=(50000,26))
r = np.sqrt(np.column_stack((mse.mean(1),mse[:,idx].mean(2))))
def ci(v):
    return ' '.join(f'{x:.8f}' for x in (v[0],*np.percentile(v[1:],[2.5,97.5])))
for i,name in enumerate('ABCDEF'):
    print(name,'RMSE',ci(r[i]))
    for j in range(min(i,2)):
        print(name,'vs','AB'[j],'gain %',ci(100*(1-r[i]/r[j])),
              'delta',ci(r[i]-r[j]),'wins ties',int((mse[i]<mse[j]).sum()),
              int((mse[i]==mse[j]).sum()))
for name,values in zip('DEF',(d,e,f)):
    print(name,'last issued gain median, zeros',np.median(values[:,-1]),
          int((values[:,-1]==0).sum()))
audit = read(gpu/'audit.gpu',12).reshape(26,250,12)[:,:146]
undo = audit[:,:,11].astype(bool)
print('open, nonzero F, raw rollback, rollback with nonzero F',
      (audit[:,:,9]>0).sum(),np.count_nonzero(f*gated),undo.sum(),
      np.count_nonzero((f*gated)[undo]))
