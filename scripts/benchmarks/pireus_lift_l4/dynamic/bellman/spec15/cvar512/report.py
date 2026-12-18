"""Read the checked L4 score streams. Report paired loss and veto counts."""
from pathlib import Path
import csv
import gzip
import sys
from hashlib import sha256

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent.parent))
from confirm64.report import check_blocks, seeds

GRID=[('Fixed16',0,0),('Guard',1,0)]+[('Stress',h,k) for h in (8,16) for k in (1,2,4,8,16)]
NAMES=['Fixed16','Both']+[f'H{h}K{k}' for _,h,k in GRID[2:]]


def digest(b):
    return sha256(b).hexdigest()


def load():
    check_blocks(1532)
    log=iter(Path('final.log').read_text().splitlines())
    assert next(log).startswith('JOB=')
    next(log)
    assert 'NVIDIA L4' in next(log)
    manifest=Path('manifest').read_text().splitlines()
    hashes={file:h for h,file in map(str.split,manifest)}
    assert all(next(log)==file+': OK' for file in hashes)
    assert [next(log) for _ in manifest]==manifest
    assert next(log)=='events.csv: OK' and next(log)=='records: OK'
    event_hash=next(log)
    record_hash=next(log)
    count=next(log)
    assert Path('compact.log').read_text().splitlines()[-3:]==[count,event_hash,record_hash]
    n=int(count.split()[0])
    packed=Path('held.gz').read_bytes()
    raw=gzip.decompress(packed)
    lines=iter(raw.splitlines(keepends=True))
    def read(label):
        chunk=b''.join(next(lines) for _ in range(n))
        assert digest(chunk)+'  '+label.split()[1]==label
        return np.loadtxt(chunk.splitlines(),delimiter=',',dtype=np.int64)

    x=read(event_hash)
    assert set(x[:,0])==set(range(1020,1532))
    assert len(set(map(tuple,x[:,[1,5]])))==n
    assert np.isin(x[:,5],[224,288]).all()
    assert np.isin(x[:,2],[250,4000]).all() and np.isin(x[:,3],[0,1]).all()
    for panel,length,noise in np.unique(x[:,[0,2,3]],axis=0):
        mask=(x[:,0]==panel)&(x[:,2]==length)&(x[:,3]==noise)
        assert np.isin(x[mask,1],seeds(panel,length,noise)).all()
    x=x[np.argsort(x[:,2],kind='stable')]
    scores=[]
    for arm,h,k in GRID:
        assert next(log)==f'CASE {arm} {h} {k}'
        assert next(log)==hashes[arm+'.ptx']+'  dyn.ptx'
        assert next(log)=='MATCH_PASS'
        a=read(next(log))
        assert np.array_equal(a[:,:2],x[:,[1,5]])
        scores.append(a)
    assert list(log)==[digest(raw)+'  held.csv',digest(packed)+'  held.gz','COMPLETE']
    assert next(lines,None) is None
    return x,np.stack(scores,axis=1)


def verify(x,d):
    f,b=d[:,0],d[:,1]
    assert np.array_equal(f[:,3],x[:,8]) and np.array_equal(f[:,3],x[:,47])
    assert np.all(d[:,:,4]==f[:,4,None]) and np.all(d[:,:,6]==f[:,5,None])
    assert np.all(d[:,1:,5]==b[:,5,None])
    accepted=b[:,7]==1
    assert np.all(b[accepted,3]==x[accepted,41])
    assert np.all(b[accepted,5]<f[accepted,5])
    assert np.all(d[~accepted,1:]==b[~accepted,None,:])
    for i,(_,h,k) in enumerate(GRID[1:],1):
        s=d[:,i]
        undo=s[:,7]==-1
        assert np.all(s[undo,2]==16)
        assert np.array_equal(s[undo,3]-s[undo,5],f[undo,3]-f[undo,5])
        assert np.all(s[~undo,:8]==b[~undo,:8])
        if k:
            assert np.all(s[accepted,9]==k*(f[accepted,5]-b[accepted,5]))
            assert np.array_equal(undo & accepted,s[:,8]>s[:,9])
            if k>1:
                assert np.all(s[:,8]<=2*d[:,i-1,8])


def es99(values):
    v=np.sort(values)[::-1]
    n,r=divmod(len(v),100)
    return (100*v[:n].sum()+r*v[n])/len(v)


def main():
    x,d=load()
    verify(x,d)
    best=np.where(np.arange(10,17)>=x[:,7,None],x[:,11::6],np.inf).min(axis=1)
    rm=np.sqrt(d[:,:,3]/250)
    regret=rm-np.sqrt(best[:,None]/250)
    harm=np.maximum(0,rm-rm[:,0,None])
    with open('metrics.csv','w',newline='') as file:
        out=csv.writer(file,lineterminator='\n')
        out.writerow('event arm n mean_regret ES99_regret max_regret ES99_harm max_harm worst_seed rollbacks added helped false ties accepted'.split())
        for w,label in [(288,'C'),(224,'B')]:
            mask=x[:,5]==w
            for i,name in enumerate(NAMES):
                r,h=regret[mask,i],harm[mask,i]
                veto=mask & (d[:,1,7]==1) & (d[:,i,7]==-1)
                diff=d[veto,i,3]-d[veto,1,3]
                out.writerow([label,name,len(r),r.mean(),es99(r),r.max(),es99(h),h.max(),
                              x[mask,1][h.argmax()] if h.max() else '',sum(d[mask,i,7]==-1),
                              veto.sum(),sum(diff<0),sum(diff>0),sum(diff==0),sum(d[mask,i,7]==1)])
    with open('decisions.csv','w',newline='') as file:
        out=csv.writer(file,lineterminator='\n')
        out.writerow(['panel','seed','window','saving','delta_sse_if_veto']+NAMES[2:])
        for i in np.flatnonzero(d[:,1,7]==1):
            saved=d[i,0,5]-d[i,1,5]
            out.writerow([*x[i,[0,1,5]],saved,d[i,0,3]-saved-d[i,1,3],*(d[i,2:,7]==-1).astype(int)])
    print(Path('metrics.csv').read_text(),end='')


if __name__=='__main__':
    main()
