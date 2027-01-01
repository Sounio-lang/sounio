"""Reconstruct fast-controller drives and verify exact GP2 replay."""
import numpy as np
from pathlib import Path
import sys

p = Path(sys.argv[1])
warm = np.fromfile(p/'warm','<i8').reshape(26,4,21)
tr = np.fromfile(p/'l4/trace.gpu','<i8').reshape(26,5,146,4,16)[:,0]
raw = np.fromfile(p/'data','<i8').reshape(26,4,292)[:,:,146:]
ar = np.stack([np.fromfile(p/f'ar{j}','<f8').reshape(26,146) for j in range(4)],1)
innov = np.rint(raw-ar).astype('<i8')
fast,vel,ema = warm[:,:,13],warm[:,:,12],warm[:,:,14]
cap = np.maximum(16,ema>>6)
# Independently check the piecewise constant predictor after the prefix.
coef = np.stack([np.fromfile(p/f'fixed{j}','<i8').reshape(26,297)[:,34:36]
                 for j in range(4)],axis=1)
pool = np.zeros((26,16,4,12),dtype='<i8')
for t in range(144):
    base = tr[:,t,:,0]-fast
    if t>=16:
        x = coef[:,:,0]*innov[:,:,t-1]+coef[:,:,1]*innov[:,:,t-2]
        np.testing.assert_array_equal(base,np.sign(x)*((abs(x)+8)//16))
        block = pool[:,(t-16)//8]
        if t%8==0:
            block[:,:,:4] = np.stack((fast,vel,ema,cap),axis=-1)
        block[:,:,4+t%8] = innov[:,:,t]-base
    err = innov[:,:,t]-tr[:,t,:,0]
    lim = np.clip(3*ema//256,4,128)
    ema = (63*ema+256*np.minimum(cap,abs(err))+32)>>6
    v = np.where(abs(err)<=lim,(err+8)>>4,(err+4*vel+4)>>3)
    fast,vel = fast+vel+v,v
    fast = np.where(tr[:,t,:,15],0,fast)
    vel = np.where(tr[:,t,:,15],0,vel)
pool.tofile('pool')
