from pathlib import Path
import hashlib,json
import numpy as np

B=4096
pool=np.fromfile('pool','<i8').reshape(26,16,4,12)
bank=np.arange(B)
g=np.arange(16)[:,None]
rows=pool[(bank+7*g)%26,(bank//26+3*g)%16].transpose(0,2,3,1).reshape(64,12,B)
initial=rows[:,:3]
drive=rows[:,3:]
assert np.max(abs(drive))<32768
drive.astype('<i2').tofile('drive')
def encode(x,k):
    x=x.reshape(-1,4,3,B)
    if k==0: return x.tobytes()
    a=np.zeros((len(x),12 if k==1 else 16,B),dtype='<i8')
    offset=8 if k==1 else 0
    a[:,offset:offset+4]=x[:,:,2]
    for axis in range(4):
        i,j,sign=(2*axis,2*axis+1,1) if k==1 else (
            [6,4,5,7][axis],[15,13,12,14][axis],[-1,1,-1,1][axis])
        u=x[:,axis&2,axis%2]
        v=x[:,(axis&2)+1,axis%2]
        a[:,i],a[:,j]=u+v,sign*(u-v)
    if k==3:
        assert np.max(abs(a))<2**31
        a=a.astype('<i4')
    return a.tobytes()
for k in range(4):
    Path(f'init{k}').write_bytes(encode(initial,k))
def advance(n,shock):
    f,v,m=initial[:n].transpose(1,0,2).copy()
    cap=drive[:n,0]
    log=[]
    for t in range(8):
        err=drive[:n,1+t]-f
        if shock and t==0: err[bank%n,bank]+=512
        lim=np.clip(3*m//256,4,128)
        nv=np.where(abs(err)<=lim,(err+8)//16,(err+4*v+4)//8)
        nm=(63*m+256*np.minimum(cap,abs(err))+32)//64
        log.append(np.stack([v,nm-m],axis=-1))
        f,v,m=f+v+nv,nv,nm
    return np.stack([f,v,m],axis=1),np.stack(log,axis=1)
def sha(x): return hashlib.sha256(x).hexdigest()
audit={}
for n in [4,8,16,32,64]:
    clean,_=advance(n,False)
    shock,log=advance(n,True)
    selected=bank%n
    assert np.all(np.any(clean[selected,:,bank]!=shock[selected,:,bank],axis=1))
    restored=shock.copy()
    restored[selected,:,bank]=initial[selected,:,bank]
    assert np.all(np.any(restored[selected,:,bank]!=shock[selected,:,bank],axis=1))
    eq=np.all(clean==restored,axis=1)
    eq[selected,bank]=True
    assert eq.all()
    assert abs(log).max()<2**31
    for k in range(5):
        record={name:sha(encode(x,k)) for name,x in [('clean',clean),('shock',shock),('restored',restored)]}
        if k==4: record['log']=sha(log.astype('<i4').tobytes())
        else: record['snapshot']=sha(encode(initial[:n],k))
        record['restored']=record.pop('restored')
        audit[f'{n}-{k}']=record
Path('expected.json').write_text(json.dumps(audit,indent=2))
