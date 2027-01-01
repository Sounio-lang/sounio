"""Subject-paired accuracy, isolation and full-bank rollback audit."""
from pathlib import Path
import sys
import numpy as np

folder = Path(sys.argv[1])
eq = np.testing.assert_array_equal
raw = (folder/'pred.gpu').read_bytes()
assert raw+(folder/'trace.gpu').read_bytes()==Path('ref.cpu').read_bytes()
p = np.frombuffer(raw,'<f8').reshape(26,5,146,4,5)
assert np.isfinite(p).all()
tr = np.fromfile(folder/'trace.gpu','<i8').reshape(26,5,146,4,16)
data = np.fromfile('data','<i8').reshape(26,4,292).transpose(0,2,1)
warm = np.fromfile('warm','<i8').reshape(26,4,21)
assert np.all(warm[:,:,2]==2) and not warm[:,:,[6,8]].any()
eq(tr[...,0],tr[...,1])
eq(p[...,2].view('i8'),p[...,3].view('i8'))
for j in range(4):
    for name,k in [('fixed',0),('gated',2)]:
        ref = np.fromfile(f'{name}{j}','<i8').reshape(26,297)[:,41:187]
        eq(ref,tr[:,0,:,j,k])
    ar = np.fromfile(f'ar{j}','<f8').reshape(26,146)
    y = np.rint(data[:,146:,j]-ar).astype('i8')
    emit = tr[:,0,:,j,2]
    ew = warm[:,j,19].copy()
    num,den = warm[:,j,17].copy(),warm[:,j,18].copy()
    for t in range(146):
        gain = np.clip(num/np.maximum(den,1),0,1)
        eq(ar[:,t]+gain*emit[:,t],p[:,0,t,j,4])
        eq(ar[:,t]+ew*warm[:,j,20].view('f8'),p[:,0,t,j,0])
        eq(ar[:,t]+tr[:,0,t,j,0]*0.25,p[:,0,t,j,2])
        ew = (7*ew+y[:,t]+4)>>3
        num+=emit[:,t]*y[:,t]
        den+=emit[:,t]**2
for i,x in enumerate(data.astype(float)/128):
    design = np.column_stack((np.ones(144),x[1:145],x[:144]))
    reg = np.eye(9)[1:]
    fit = np.linalg.lstsq(np.vstack((design,reg)),np.vstack((x[2:146],np.zeros((8,4)))),rcond=None)[0]
    expected = np.column_stack((np.ones(146),x[145:-1],x[144:-2]))@fit
    np.testing.assert_allclose(expected,p[i,0,:,:,1]/128,rtol=0,atol=1e-10)

# Audit immediate physical rollback and decoded state continuity.
undo = tr[...,4].astype(bool)
assert not tr[...,5].any()
eq(tr[...,6:9][undo],tr[...,12:15][undo])
eq(tr[...,9:12][~undo],tr[...,12:15][~undo])
after = tr[:,:,:-1,:,12:15].copy()
after[tr[:,:,:-1,:,15].astype(bool),:2] = 0
eq(after,tr[:,:,1:,:,6:9])
natural = undo[:,0]
print('clean gate, rollback, rollback by ROI, people',tr[:,0,:,:,3].sum(),natural.sum(),
      natural.sum((0,1)),natural.any((1,2)).sum())
print('changed proposals restored',np.any(tr[:,0,:,:,6:9]!=tr[:,0,:,:,9:12],axis=-1)[natural].sum())
print('extra perturbation rollbacks',undo[:,1:].sum(),'physical mismatches',tr[...,5].sum())
print('persistent bytes A-E and E scratch',np.fromfile(folder/'sizes.gpu','<i8'))
changes = []
bitdiff = []
for src in range(4):
    keep = np.arange(4)!=src
    clean,shock = p[:,0],p[:,src+1]
    eq(clean[:,:65].view('i8'),shock[:,:65].view('i8'))
    assert np.all(np.any(shock[:,65:,src]!=clean[:,65:,src],axis=1))
    eq(tr[:,0][:,:,keep],tr[:,src+1][:,:,keep])
    a,b = clean[:,65:,keep],shock[:,65:,keep]
    changes.append((a-b)/128)
    bitdiff.append(a.view('i8')!=b.view('i8'))
diff = np.array(changes).reshape(-1,5)
print('foreign targets per arm',len(diff),'changed',np.array(bitdiff).reshape(-1,5).sum(0))
print('RMS',np.sqrt(np.mean(diff**2,axis=0)),'max',np.abs(diff).max(0))
err = ((p[:,0]-data[:,146:,:,None])/128)**2
mse = err.mean((1,2)).T
rng = np.random.default_rng(59273)
idx = rng.integers(26,size=(50000,26))
r = np.sqrt(np.column_stack((mse.mean(1),mse[:,idx].mean(2))))
def ci(v):
    return ' '.join(f'{x:.8f}' for x in (v[0],*np.percentile(v[1:],[2.5,97.5])))
for i,name in enumerate('ABCDE'):
    print(name,'RMSE',ci(r[i]),'regions',np.sqrt(err[:,:,:,i].mean((0,1))))
    for j in range(i):
        print(name,'vs','ABCDE'[j],'delta',ci(r[i]-r[j]),'gain %',ci(100*(1-r[i]/r[j])),
              'wins ties',int((mse[i]<mse[j]).sum()),int((mse[i]==mse[j]).sum()))
