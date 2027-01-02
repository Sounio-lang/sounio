"""Independent oracle. Build full signed dyads before deleting only zero coordinates."""
import hashlib,json
from pathlib import Path
import numpy as np
from config import modes,sizes,layout

pool=np.fromfile('pool','<i8').reshape(26,16,4,12)
assert np.abs(pool[:,:,:,3:]).max()<32768
def encode(x,k,stride):
    b=x.shape[-1]
    x=x.reshape(-1,4,3,b)
    a=np.zeros((len(x),16,b),dtype='<i8')
    offset=8 if k==0 else 0
    a[:,offset:offset+4]=x[:,:,2]
    for axis in range(4):
        i,j,sign=(2*axis,2*axis+1,1) if k==0 else (
            [6,4,5,7][axis],[15,13,12,14][axis],[-1,1,-1,1][axis])
        u=x[:,axis&2,axis%2]
        v=x[:,(axis&2)+1,axis%2]
        a[:,i],a[:,j]=u+v,sign*(u-v)
    if k>=2:
        assert not a[:,8:12].any()
        compact=np.concatenate((a[:,:8],a[:,12:]),axis=1)
        np.testing.assert_array_equal(a,np.insert(compact,[8]*4,0,axis=1))
        a=np.pad(compact,((0,0),(0,stride-12),(0,0)))
    assert np.max(abs(a))<2**31
    return hashlib.sha256(a[:,:stride].astype('<i4')).hexdigest()
# Compute every real window once, independently of device mapping.
def evolve(kick):
    f,v,m=pool[:,:,:,:3].transpose(3,0,1,2).copy()
    cap=pool[:,:,:,3]
    for t in range(8):
        err=pool[:,:,:,4+t]-f+(kick if t==0 else 0)
        lim=np.clip(3*m//256,4,128)
        nv=np.where(abs(err)<=lim,(err+8)//16,(err+4*v+4)//8)
        m=(63*m+256*np.minimum(cap,abs(err))+32)//64
        f,v=f+v+nv,nv
    return np.stack([f,v,m],axis=-1)
clean,hit=evolve(0),evolve(512)
audit={}
for mode in modes:
    for n in sizes:
        for k in range(4):
            b,stride,size=layout(mode,n,k)
            bank=np.arange(b)
            group=np.arange(n//4)[:,None]
            def gather(source):
                a=source[(bank+7*group)%26,(bank//26+3*group)%16]
                return a.transpose(0,2,3,1).reshape(n,3,b)
            initial=gather(pool[:,:,:,:3])
            x=gather(clean)
            row={'checkpoint':encode(initial,k,stride),'clean':encode(x,k,stride)}
            target=bank%n
            g=target//4
            y=hit[(bank+7*g)%26,(bank//26+3*g)%16,target%4]
            assert np.all(np.any(x[target,:,bank]!=y,axis=1))
            assert np.all(np.any(initial[target,:,bank]!=y,axis=1))
            x[target,:,bank]=y
            row['shock']=encode(x,k,stride)
            x[target,:,bank]=initial[target,:,bank]
            row['restored']=encode(x,k,stride)
            audit[f'{mode}-{n}-{k}']=row
Path('expected.json').write_text(json.dumps(audit,sort_keys=True,indent=2))
