"""Check frozen controller outputs, then evaluate the matched comparator."""
import hashlib
from pathlib import Path
import subprocess
import sys
import numpy as np

gpu = Path(sys.argv[1])
manifest = Path(sys.argv[2])
files = manifest.read_text().splitlines()[1:]
assert len(files)==10
for line in files:
    sha,name = line.split()
    assert hashlib.sha256((gpu/name).read_bytes()).hexdigest()==sha
parent = Path(__file__).resolve().parents[1]/'gain'
subprocess.run([sys.executable,parent/'verify.py',gpu],check=True,
               stdout=subprocess.DEVNULL)

def read(path,n):
    return np.fromfile(path,'<i8').reshape(-1,n)

history = read('innov',292)[:,32:146]
np.testing.assert_array_equal(history,read('train114',114))
c = np.zeros_like(history)
for t in range(1,114):
    c[:,t] = (7*c[:,t-1]+history[:,t-1]+4)//8
alpha = np.clip((c*history).sum(1)/np.maximum(1,(c*c).sum(1)),0,1)
ew = read(gpu/'scalar.gpu',146)
np.testing.assert_array_equal(ew[:,0],(7*c[:,-1]+history[:,-1]+4)//8)
old = read(gpu/'six.gpu',9).view('<f8').reshape(26,146,9)
fit = read('ar.cpu',146).view('<f8') + alpha[:,None]*ew
expected = np.stack([old[:,:,0],old[:,:,1],fit,old[:,:,2],old[:,:,5],
                     np.broadcast_to(alpha[:,None],fit.shape)],axis=-1)
actual = read(gpu/'five.gpu',6).reshape(26,146,6)
np.testing.assert_array_equal(actual,expected.view('<i8'))
print('EWMA gain median, zeros, ones',np.median(alpha),(alpha==0).sum(),(alpha==1).sum())
pred = actual.view('<f8')[:,:,:5]
obs = read('bold.raw',292)[:,146:]
mse = (((pred-obs[:,:,None])/128)**2).mean(1).T
idx = np.random.default_rng(59273).integers(26,size=(50000,26))
r = np.sqrt(np.column_stack((mse.mean(1),mse[:,idx].mean(2))))
def ci(v):
    return ' '.join(f'{x:.8f}' for x in (v[0],*np.percentile(v[1:],[2.5,97.5])))
for i,name in enumerate('ABCDE'):
    print(name,'RMSE',ci(r[i]))
    for j in range(min(i,3)):
        print(name,'vs','ABC'[j],'gain %',ci(100*(1-r[i]/r[j])),
              'delta',ci(r[i]-r[j]),'wins ties',int((mse[i]<mse[j]).sum()),
              int((mse[i]==mse[j]).sum()))
audit = read(gpu/'audit.gpu',12).reshape(26,250,12)[:,:146]
undo = audit[:,:,11].astype(bool)
assert undo.sum()==426
np.testing.assert_array_equal(audit[:,:,:3][undo],audit[:,:,6:9][undo])
print('gate openings, rollbacks, rollbacks with scaled output',
      (audit[:,:,9]>0).sum(),undo.sum(),(pred[:,:,4]!=pred[:,:,0])[undo].sum())
