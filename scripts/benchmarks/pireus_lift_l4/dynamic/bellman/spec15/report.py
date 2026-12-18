"""Audit GPU launches, measure rollback, split paired error and bootstrap tails."""
import gzip
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from confirm64.report import AGES, check_blocks, digest, save, seeds
from risk64.analyze import es95, tail_plan

NAMES = ['Fixed16', 'Late', 'Spec']


def load():
    check_blocks(252)
    log = iter(Path('final.log').read_text().splitlines())
    print(next(log))
    next(log)
    assert 'NVIDIA L4' in next(log)
    manifest = (ROOT / 'manifest').read_text().splitlines()
    kernels = {k:h for h,k in map(str.split, manifest)}
    assert all(next(log) == k+': OK' for k in kernels)
    assert [next(log) for _ in manifest] == manifest
    packed = Path('held.gz').read_bytes()
    raw = gzip.decompress(packed)
    lines = iter(raw.splitlines(keepends=True))
    def read(count, expected_hash, name):
        chunk = b''.join(next(lines) for _ in range(count))
        assert digest(chunk)+'  '+name == expected_hash
        return np.loadtxt(chunk.splitlines(), delimiter=',', dtype=np.int64)
    records, events = [], []
    for start in range(188, 252, 8):
        assert next(log) == f'BATCH {start}'
        assert next(log).endswith(f'  states{start}')
        h = next(log)
        events.append(read(int(next(log)), h, f'events{start}'))
        expected = [(s,w) for p in range(start,start+8) for n in (250,4000)
                    for noise in (0,1) for w in (224,288) for s in seeds(p,n,noise)]
        rows = []
        for arm in NAMES:
            assert next(log) == 'CASE '+arm
            assert next(log) == kernels[arm+'.ptx']+'  dyn.ptx'
            assert next(log) == 'MATCH_PASS'
            row = read(len(expected), next(log), 'scores')
            assert np.array_equal(row[:, :2], expected)
            rows.append(row)
        records.append(np.stack(rows, axis=1))
    assert next(log) == digest(raw)+'  held.csv'
    assert next(log) == digest(packed)+'  held.gz'
    assert next(log) == 'COMPLETE' and next(lines,None) is None
    return np.concatenate(records), np.concatenate(events)


def verify(d, x):
    # Columns: seed, window, final decision, SSE250, SSE15, paid16, shadow16, action.
    hit = d[:,0,2] == 3
    assert np.array_equal(d[hit,0,:2], x[:,[1,5]])
    assert np.all(d[:,:,4] == d[:,0,4,None])
    assert np.all(d[:,:,6] == d[:,0,5,None])
    assert np.array_equal(d[hit,0,3], x[:,8])
    assert np.all(d[:,1,5] == d[:,2,5])
    action = d[:,2,7]
    fired = d[:,1,2] == 15
    assert np.all(~fired | hit)
    assert np.array_equal(d[:,1,7], fired.astype(int))
    assert np.array_equal(action, np.where(fired, np.where(d[:,1,5]<d[:,0,5],1,-1),0))
    assert np.array_equal(d[hit,1,3], np.where(fired[hit], x[:,41], x[:,47]))
    assert np.all(d[~fired,:,3] == d[~fired,0,3,None])
    assert np.array_equal(d[action==1,1], d[action==1,2])
    undo = action == -1
    assert np.all(d[undo,2,2] == 16)
    assert np.array_equal(d[undo,2,3]-d[undo,2,5], d[undo,0,3]-d[undo,0,5])
    return hit


def decompose(sub):
    rm = np.sqrt(sub[:,:,3]/250)
    diff = sub[:,:,3]-sub[:,0,3,None]
    instant = sub[:,:,5]-sub[:,0,5,None]
    scale = 250*(rm+rm[:,0,None])
    terms = np.stack([instant,diff-instant],axis=-1)
    parts = terms/np.where(scale==0,1,scale)[:,:,None]
    assert np.allclose(parts.sum(2),rm-rm[:,0,None])
    return rm, terms, parts


def worst(v):
    # Equal weights across any ties at the upper-tail boundary.
    mass = len(v)/20
    cut = np.sort(v)[-int(np.ceil(mass))]
    above = v>cut
    return (above+(v==cut)*((mass-above.sum())/(v==cut).sum()))/mass


def bootstrap(regret, harm, mse, rng):
    plans = list(map(tail_plan,np.column_stack([regret,harm]).T))
    n = len(mse)
    def calc(w):
        mass = w.sum(1)
        tails = np.column_stack([es95(plan,w,mass) for plan in plans])
        return np.stack([w@regret/mass[:,None],tails[:,:3],tails[:,3:],
                         np.sqrt(w@mse/mass[:,None])],axis=1)
    draws = [calc(np.ones((1,n)))]
    for _ in range(100):
        draws.append(calc(rng.multinomial(n,np.full(n,1/n),size=100)))
    return np.concatenate(draws)


def main():
    d,x = load()
    hit = verify(d,x)
    metrics, ci, tails, splits, outcomes = [], [], [], [], []
    extremes = []
    rng = np.random.default_rng(41812)
    for w,label in [(288,'C'),(224,'B')]:
        mask = d[:,0,1]==w
        sub = d[mask & hit]
        a = sub[:,2,7]
        print(label, len(sub), 'accepted', (a==1).sum(), 'rolled back', (a==-1).sum())
        rm, terms, parts = decompose(sub)
        harm = np.maximum(0,rm-rm[:,0,None])
        y = x[x[:,5]==w]
        oracle = np.where(AGES>=y[:,7,None],y[:,11::6],np.inf).min(axis=1)
        reg = rm-np.sqrt(oracle[:,None]/250)
        assert np.all(reg>=0)
        draws = bootstrap(reg,harm,sub[:,:,3]/250,rng)
        for i,name in enumerate(NAMES):
            metrics.append([label,name,len(sub),*draws[0,:,i],harm[:,i].max(),
                            (harm[:,i]>16).sum(),np.sqrt(d[mask,i,3].mean()/250)])
        for i,j in [(2,0),(2,1),(1,0)]:
            for k,m in enumerate(['regret','ES95_regret','ES95_harm','pooled_RMSE']):
                v = draws[:,k,i]-draws[:,k,j]
                ci.append([label,NAMES[i],NAMES[j],m,v[0],*np.percentile(v[1:],[2.5,97.5])])
        for group,keep in [('cross',np.ones(len(a),dtype=bool)),('trigger',a!=0),('accept',a==1),('rollback',a==-1)]:
            if not keep.any():
                continue
            for i in (1,2):
                v = rm[keep,i]-rm[keep,0]
                splits.append([label,group,NAMES[i],len(v),*terms[keep,i].sum(0),
                               *parts[keep,i].mean(0),v.mean(),(v<0).sum(),(v>0).sum()])
                outcomes.append([label,group,NAMES[i],len(v),np.sqrt(sub[keep,i,3].mean()/250),
                                 reg[keep,i].mean(),worst(reg[keep,i])@reg[keep,i],
                                 worst(harm[keep,i])@harm[keep,i],harm[keep,i].max()])
        if (a!=0).any():
            keep = a!=0
            for i in (1,2):
                idx = harm[:,i].argmax()
                weight = worst(harm[keep,i])
                q = weight @ (parts[keep,i]*(harm[keep,i,None]>0))
                extremes.append([label,NAMES[i],*q,q.sum(),sub[idx,0,0],a[idx],
                                 *terms[idx,i],*parts[idx,i],harm[idx,i]])
        for ranking in (1,2):
            weight = worst(harm[:,ranking])
            for i in (1,2):
                # Use positive losses only. Also report the signed contrast on
                # the ranking arm's strictly positive subset for attribution.
                components = weight @ (parts[:,i]*(harm[:,i,None]>0))
                signed = weight @ (parts[:,i]*(harm[:,ranking,None]>0))
                if i==ranking:
                    assert np.isclose(components.sum(),draws[0,2,i])
                tails.append([label,NAMES[ranking],NAMES[i],*components,components.sum(),
                              *signed,signed.sum()])
    save('extremes','event arm trigger_ES95_16 trigger_ES95_17_250 trigger_ES95 worst_seed spec_action worst_SSE16 worst_SSE17_250 worst_RMSE16 worst_RMSE17_250 worst_loss',extremes)
    save('metrics','event arm n regret ES95_regret ES95_harm pooled_RMSE max_harm over16 all_pooled',metrics)
    save('contrasts','event arm ref metric delta lo hi',ci)
    save('decomposition','event subset arm n delta_SSE16 delta_SSE17_250 delta_RMSE16 delta_RMSE17_250 delta_RMSE wins losses',splits)
    save('tails','event ranking arm harm16 harm17_250 total signed16 signed17_250 signed_total',tails)
    save('subsets','event subset arm n pooled_RMSE regret ES95_regret ES95_harm max_harm',outcomes)


if __name__ == '__main__':
    main()
