import ctypes as c
import json
import numpy as np

# Force both first mismatches on the very first step of stream 768.
z=(1+768//32*320*1000000)*0x9e3779b97f4a7c15 % 2**64
z=((z^(z>>30))*0xbf58476d1ce4e5b9) % 2**64
z=((z^(z>>27))*0x94d049bb133111eb) % 2**64
z^=z>>31
eta=((z>>3)&15)*2-14-2*((z>>7)&1)
stress=[262149-eta+2,2,-6,262147]
out=np.zeros((2,256,5,6),dtype='i8')
stats=np.zeros((2,256,4),dtype='i8')
c.CDLL('./mixed.so').run(c.c_void_p(out.ctypes.data),c.c_void_p(stats.ctypes.data),c.c_int64(stress[0]),c.c_int64(stress[3]))
assert not stats[0].any() and np.all(stats[1].sum(0)>0)
print(stress,stats.sum(1),out[:,0,0])
json.dump(dict(stress=stress,stats=stats.sum(1).tolist(),out=out.tolist()),open('oracle.json','w'))
