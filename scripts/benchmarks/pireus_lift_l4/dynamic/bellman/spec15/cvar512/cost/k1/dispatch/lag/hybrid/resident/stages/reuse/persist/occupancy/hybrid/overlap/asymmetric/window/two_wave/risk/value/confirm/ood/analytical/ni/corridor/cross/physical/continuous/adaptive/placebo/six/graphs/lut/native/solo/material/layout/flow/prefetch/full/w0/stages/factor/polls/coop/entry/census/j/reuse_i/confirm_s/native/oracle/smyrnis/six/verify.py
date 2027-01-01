"""Recheck each prefix with QR/SVD least squares and resample subjects."""
from pathlib import Path
import sys
import numpy as np

gpu, five = map(Path,sys.argv[1:])
def read(path,cols):
    return np.fromfile(path,'<i8').reshape(-1,cols)

data = read('bold.raw',292)
base = read(gpu/'base.gpu',3).reshape(26,146,3)
for seq,vals in zip(data,base):
    x,y = seq[:145],seq[1:146]
    den = 145*(x@x)-x.sum()**2
    a = 145*(x@y)-x.sum()*y.sum()
    b = y.sum()*(x@x)-x.sum()*(x@y)
    lag = seq[145:291]
    np.testing.assert_array_equal(vals,np.column_stack((lag,a*lag+b,np.full(146,den))))
pred = [base[:,:,0],base[:,:,1]/base[:,:,2]]
ar = np.fromfile(gpu/'adaptive.gpu','<f8').reshape(26,146,2)
cpu = np.empty_like(ar)
maxerr = 0
for i,seq in enumerate(data.astype(float)):
    for t in range(146,292):
        for p in (1,2):
            y = seq[p:t]
            x = seq[p-1:t-1]
            sx,sy,n = x.sum(),y.sum(),len(y)
            a,d = n*(x@x)-sx*sx,n*(x@y)-sx*sy
            assert a>0
            design = [np.ones(n),x]
            if p==1:
                forecast = (sy+(d/a)*(n*seq[t-1]-sx))/n
            else:
                z = seq[:t-2]
                sz = z.sum()
                b,c,e = n*(x@z)-sx*sz,n*(z@z)-sz*sz,n*(z@y)-sz*sy
                det = a*c-b*b
                assert det>0
                k,h = (d*c-b*e)/det,(a*e-b*d)/det
                forecast = (sy+k*(n*seq[t-1]-sx)+h*(n*seq[t-2]-sz))/n
                design.append(z)
            cpu[i,t-146,p-1] = forecast
            coef = np.linalg.lstsq(np.column_stack(design),y,rcond=None)[0]
            check = coef @ np.r_[1.,seq[t-p:t][::-1]]
            maxerr = max(maxerr,abs(check-forecast))
assert maxerr<1e-8
np.testing.assert_array_equal(cpu.view('u8'),ar.view('u8'))
print('AR bit differences 0, max independent error in SD',maxerr/128)
pred.extend([ar[:,:,0],ar[:,:,1]])
bank = read(five/'bank',409)
ids = np.r_[21835:21861,np.flatnonzero(bank[:21835,128]<0)]
assert len(ids)==383
for arm in ('slow','k1'):
    ref = read('slow.cpu',409) if arm=='slow' else bank[ids].copy()
    if arm=='k1':
        ref[:,408] = read(five/'eligibility',1)[ids,0]
    raw = np.fromfile(gpu/(arm+'.gpu'),'<i8')
    state = read(gpu/(arm+'.state'),17)
    trace = raw[384*32:].reshape(384,280)
    row = raw[:384*32].reshape(384,32)
    expected = ref[np.arange(384)%len(ref)]
    np.testing.assert_array_equal(state,expected[:,97:114])
    np.testing.assert_array_equal(row,expected[:,97:129])
    np.testing.assert_array_equal(trace,expected[:,129:])
    if arm=='slow':
        assert not state[:,12:14].any() and not trace[:,12:14].any()
    print(arm,'eligible, rollbacks',trace[:26,279].sum(),(row[:26,31]<0).sum())
    pred.append(trace[:26,24:170])
mse = np.mean(((np.array(pred)-data[:,146:])/128)**2,axis=2)
idx = np.random.default_rng(59273).integers(26,size=(50000,26))
r = np.sqrt(np.column_stack((mse.mean(1),mse[:,idx].mean(2))))
def ci(v):
    return ' '.join(f'{x:.8f}' for x in (v[0],*np.percentile(v[1:],[2.5,97.5])))
for i,arm in enumerate(('last','frozen','ar1','ar2','slow','full')):
    print(arm,'RMSE',ci(r[i]),'full minus arm',ci(r[5]-r[i]),'gain %',ci(100*(1-r[5]/r[i])),
          'full wins',int((mse[5]<mse[i]).sum()))
print('retained absolute gap %',ci(100*(r[3]-r[5])/(r[1]-r[5])))
print('AR2 vs AR1 delta',ci(r[3]-r[2]))
