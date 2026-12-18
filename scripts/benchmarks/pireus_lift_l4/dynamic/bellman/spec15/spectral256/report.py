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

ARMS = ['Fixed16', 'Spec', 'Guard']


def digest(b):
    return hashlib.sha256(b).hexdigest()


def extract():
    check_blocks(508)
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
    for start in range(252, 508, 8):
        assert next(log) == f'BATCH {start}'
        assert next(log).endswith(f'  states{start}')
        sha = next(log)
        x = read(int(next(log)), sha, f'events{start}')
        expected = [(s,w) for p in range(start,start+8) for n in (250,4000)
                    for noise in (0,1) for w in (224,288) for s in seeds(p,n,noise)]
        rows = []
        for arm in ARMS:
            assert next(log) == 'CASE ' + arm
            assert next(log) == hashes[arm+'.ptx'] + '  dyn.ptx'
            assert next(log) == 'MATCH_PASS'
            r = read(len(expected), next(log), 'scores')
            assert np.array_equal(r[:,:2],expected)
            rows.append(r)
        d = np.stack(rows,axis=1)
        hit = d[:,0,2]==3
        assert np.array_equal(d[hit,0,:2],x[:,[1,5]])
        assert np.all(d[~hit,:,3]==d[~hit,0,3,None])
        assert not d[~hit,:,7].any()
        blocks.append(np.column_stack([x,d[hit].reshape(len(x),36)]))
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


def summarize():
    data = np.loadtxt('crossings.gz',delimiter=',',dtype=np.int64)
    x = data[:,:-36]
    d = data[:,-36:].reshape(-1,3,12)
    f,s,g = d.transpose(1,0,2)
    assert set(x[:,0])==set(range(252,508))
    assert np.array_equal(f[:,[0,1,3]],x[:,[1,5,8]])
    assert np.all(d[:,:,4]==f[:,4,None]) and np.all(d[:,:,6]==f[:,5,None])
    assert np.all(d[:,:,8:]==f[:,None,8:])
    k,j,u,v = f[:,8:].T
    flag = ((j==-16)|(abs(k)==16)) & (v==0) & (abs(u)<16)
    fired = s[:,7]!=0
    assert np.array_equal(s[:,7],np.where(fired,np.where(s[:,5]<f[:,5],1,-1),0))
    veto = flag & (s[:,7]==1)
    assert np.array_equal(g[:,7],np.where(veto,-1,s[:,7]))
    assert np.array_equal(g[~veto],s[~veto])
    assert np.array_equal(s[:,5],g[:,5])
    assert np.array_equal(s[s[:,7]==1,3],x[s[:,7]==1,41])
    for arm in (s,g):
        undo = arm[:,7]==-1
        assert np.all(arm[undo,2]==16)
        assert np.array_equal(arm[undo,3]-arm[undo,5],f[undo,3]-f[undo,5])
    assert np.array_equal(f[:,3],x[:,47])
    best = np.where(np.arange(10,17)>=x[:,7,None],x[:,11::6],np.inf).min(axis=1)
    rm = np.sqrt(d[:,:,3]/250)
    reg = rm-np.sqrt(best[:,None]/250)
    harm = np.maximum(0,rm-rm[:,0,None])
    with open('metrics.csv','w',newline='') as file:
        out = csv.writer(file,lineterminator='\n')
        out.writerow('event arm n mean_regret ES99_regret max_regret ES99_harm max_harm worst_seed rollbacks'.split())
        for w,label in [(288,'C'),(224,'B')]:
            mask = f[:,1]==w
            chosen = mask & veto
            print(label,'crossings',mask.sum(),'original accepts',sum(mask & (s[:,7]==1)),
                  'vetoes',chosen.sum(),'false',sum(chosen & (s[:,3]<g[:,3])),
                  'ties',sum(chosen & (s[:,3]==g[:,3])),'saved',sum(chosen & (s[:,3]>g[:,3])),
                  'vetoed wins vs fixed',sum(chosen & (s[:,3]<f[:,3])))
            for i,name in enumerate(ARMS):
                r,h = reg[mask,i],harm[mask,i]
                out.writerow([label,name,len(r),r.mean(),es99(r),r.max(),es99(h),h.max(),
                              f[mask,0][h.argmax()] if h.max() else '',sum(d[mask,i,7]==-1)])
    with open('vetoes.csv','w',newline='') as file:
        out = csv.writer(file,lineterminator='\n')
        out.writerow('seed window k15 j15 k16 j16 fixed spec guard'.split())
        for i in np.flatnonzero(veto):
            out.writerow([*f[i,:2],*f[i,8:],*rm[i]])
    print(Path('metrics.csv').read_text(), end='')


if __name__=='__main__':
    if '--extract' in sys.argv:
        extract()
    summarize()
