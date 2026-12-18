"""Verify every block and retain paired crossing scores for compact reproduction."""
import csv
import gzip
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent.parent))
from confirm64.report import check_blocks, seeds

ARMS = ['Fixed16', 'Spec', 'Spectral', 'Forced', 'Both']


def digest(b):
    return hashlib.sha256(b).hexdigest()


def extract():
    check_blocks(1020)
    log = iter(Path('final.log').read_text().splitlines())
    assert next(log).startswith('JOB=')
    next(log)
    assert 'NVIDIA L4' in next(log)
    manifest = Path('manifest').read_text().splitlines()
    hashes = {k: h for h, k in map(str.split, manifest)}
    for k in hashes:
        assert next(log) == k + ': OK'
    assert [next(log) for _ in manifest] == manifest
    raw = Path('held.gz').read_bytes()
    data = gzip.decompress(raw)
    lines = iter(data.splitlines(keepends=True))
    def read(n, sha, name):
        chunk = b''.join(next(lines) for _ in range(n))
        assert digest(chunk) + '  ' + name == sha
        return np.loadtxt(chunk.splitlines(), dtype=np.int64, delimiter=',')
    blocks = []
    for start in range(508, 1020, 8):
        assert next(log) == f'BATCH {start}'
        assert next(log).endswith(f'  states{start}')
        sha = next(log)
        x = read(int(next(log)), sha, f'events{start}')
        expected = [(s,w) for p in range(start,start+8) for n in (250,4000)
                    for noise in (0,1) for w in (224,288) for s in seeds(p,n,noise)]
        rows = []
        for arm in ARMS:
            assert next(log) == 'CASE ' + arm
            assert next(log) == hashes[(arm if arm in ARMS[:2] else 'Guard')+'.ptx'] + '  dyn.ptx'
            assert next(log) == 'MATCH_PASS'
            r = read(len(expected), next(log), 'scores')
            assert np.array_equal(r[:,:2],expected)
            rows.append(r)
        d = np.stack(rows,axis=1)
        hit = d[:,0,2]==3
        assert np.array_equal(d[hit,0,:2],x[:,[1,5]])
        assert np.all(d[~hit,:,3]==d[~hit,0,3,None])
        assert not d[~hit,:,7].any()
        blocks.append(np.column_stack([x,d[hit].reshape(len(x),70)]))
    hashes = [digest(data)+"  held.csv",digest(raw)+"  held.gz"]
    footer = list(log)
    if footer != hashes+["COMPLETE"]:
        # Slurm may close the process-substitution tee before its last flush.
        assert footer == hashes[:len(footer)]
        assert Path("remote.sha256").read_text().splitlines() == hashes
    assert next(lines,None) is None
    with gzip.GzipFile('crossings.gz','wb',mtime=0) as out:
        np.savetxt(out,np.concatenate(blocks),fmt='%d',delimiter=',')


def es99(v):
    # Descending order, fractional mass at the 1% boundary.
    v = np.sort(v)[::-1]
    n, r = divmod(len(v),100)
    return (100*v[:n].sum()+r*v[n])/len(v)


def ar(k,x):
    z=k*x
    return np.sign(z)*((abs(z)+8)//16)


def audit(x,d):
    fixed,spec,spectral,forced,both=d.transpose(1,0,2)
    assert set(x[:,0])==set(range(508,1020))
    assert np.array_equal(fixed[:,[0,1,3]],x[:,[1,5,8]])
    assert np.all(d[:,:,4]==fixed[:,4,None]) and np.all(d[:,:,6]==fixed[:,5,None])
    assert np.all(d[:,:,8:]==fixed[:,None,8:])
    assert np.all(d[:,1:,5]==spec[:,5,None])
    k,j,u,v,a,b=fixed[:,8:].T
    fired=spec[:,7]!=0
    assert np.array_equal(spec[:,7],np.where(fired,np.where(spec[:,5]<fixed[:,5],1,-1),0))
    accepted=spec[:,7]==1
    assert np.array_equal(spec[accepted,3],x[accepted,41])
    assert np.array_equal(fixed[:,3],x[:,47])
    err=b-ar(k,a)  # used only for j=0 below
    kick=(err+4)>>3
    saved=fixed[:,5]-err**2
    y17=ar(u,b)
    gap=ar(k,b)+kick-y17
    gap2=ar(k,y17)+2*kick+((4*kick-gap+4)>>3)-ar(u,y17)
    eligible=(j==0)&(v==0)&(abs(k)<16)&(abs(u)<16)&(k!=u)
    assert np.all((~eligible)|(~accepted)|(err**2==spec[:,5]))
    sp=accepted&((j==-16)|(abs(k)==16))&(v==0)&(abs(u)<16)
    fo=accepted&eligible&(saved>0)&(abs(err)>128)&(abs(gap)>128)&(gap**2+gap2**2>saved)
    assert not (sp&fo).any()
    for arm,mask in [(spec,np.zeros_like(sp)),(spectral,sp),(forced,fo),(both,sp|fo)]:
        assert np.array_equal(arm[:,7],np.where(mask,-1,spec[:,7]))
        assert np.array_equal(arm[~mask],spec[~mask])
        undo=arm[:,7]==-1
        assert np.all(arm[undo,2]==16)
        assert np.array_equal(arm[undo,3]-arm[undo,5],fixed[undo,3]-fixed[undo,5])
    assert np.array_equal(both[:,3],spectral[:,3]+forced[:,3]-spec[:,3])
    return sp,fo


def summarize():
    data=np.loadtxt('crossings.gz',delimiter=',',dtype=np.int64)
    x=data[:,:-70]
    d=data[:,-70:].reshape(-1,5,14)
    sp,fo=audit(x,d)
    best=np.where(np.arange(10,17)>=x[:,7,None],x[:,11::6],np.inf).min(axis=1)
    rm=np.sqrt(d[:,:,3]/250)
    reg=rm-np.sqrt(best[:,None]/250)
    harm=np.maximum(0,rm-rm[:,0,None])
    with open('metrics.csv','w',newline='') as file:
        out=csv.writer(file,lineterminator='\n')
        out.writerow('event arm n mean_regret ES99_regret max_regret ES99_harm max_harm worst_seed rollbacks vetoes false ties wins_vs_fixed accepted'.split())
        for w,label in [(288,'C'),(224,'B')]:
            mask=x[:,5]==w
            for i,name in enumerate(ARMS):
                r,h=reg[mask,i],harm[mask,i]
                veto=mask & (d[:,1,7]==1) & (d[:,i,7]==-1)
                out.writerow([label,name,len(r),r.mean(),es99(r),r.max(),es99(h),h.max(),
                              x[mask,1][h.argmax()] if h.max() else '',sum(d[mask,i,7]==-1),
                              veto.sum(),sum(veto & (rm[:,1]<rm[:,i])),sum(veto & (rm[:,1]==rm[:,i])),
                              sum(veto & (rm[:,1]<rm[:,0])),sum(d[mask,i,7]==1)])
    with open('vetoes.csv','w',newline='') as file:
        out=csv.writer(file,lineterminator='\n')
        out.writerow('panel seed window veto k15 j15 k16 j16 fixed spec both'.split())
        for i in np.flatnonzero(sp|fo):
            out.writerow([*x[i,[0,1,5]],'spectral' if sp[i] else 'forced',*d[i,0,8:12],*rm[i,[0,1,4]]])
    print(Path('metrics.csv').read_text(),end='')


if __name__=='__main__':
    if '--extract' in sys.argv:
        extract()
    summarize()
