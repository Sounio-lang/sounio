"""Supplementary paired intervals on C. Resample complete panels, not vetoes."""
import csv
import numpy as np
from report import NAMES as ARMS, es99, load, verify


def tails(values, panels, weights, total):
    order = np.argsort(-values)
    # Keep the leading events until each draw has enough tail weight.
    k = min(512,len(values))
    while True:
        idx = order[:k]
        cumulative = weights[:,panels[idx]].cumsum(axis=1)
        if np.all(cumulative[:,-1] >= total/100):
            break
        k = min(2*k,len(values))
    mass = np.minimum(cumulative,total[:,None]/100)
    return np.diff(mass,axis=1,prepend=0) @ values[idx] * 100 / total


def main():
    rows,d = load()
    verify(rows,d)
    mask = rows[:,5]==288
    rows,d = rows[mask],d[mask]
    groups = rows[:,0]-1020
    rm = np.sqrt(d[:,:,3]/250)
    feasible = np.arange(10,17)>=rows[:,7,None]
    best = np.where(feasible,rows[:,11:53:6],np.inf).min(axis=1)
    regret = rm-np.sqrt(best[:,None]/250)
    harm = np.maximum(0,rm-rm[:,0,None])
    rng = np.random.default_rng(10201531)
    counts = np.bincount(groups,minlength=512)
    totals = np.array([np.bincount(groups,weights=r,minlength=512) for r in regret.T]).T

    def measures(w):
        mass = w @ counts
        result = [w @ totals / mass[:,None]]
        for table in [regret,harm]:
            result.append(np.column_stack([tails(v,groups,w,mass) for v in table.T]))
        return np.stack(result,axis=1)

    base = measures(np.ones((1,512)))[0]
    assert np.allclose(base[0],regret.mean(axis=0))
    for j,table in enumerate([regret,harm],1):
        assert np.allclose(base[j],[es99(col) for col in table.T])
    draws = np.concatenate([measures(rng.multinomial(512,np.full(512,1/512),size=100))
                            for _ in range(100)])
    with open('paired.csv','w',newline='') as file:
        out = csv.writer(file,lineterminator='\n')
        out.writerow('arm reference metric delta lo95 hi95'.split())
        for i,j in [(i,j) for i in range(2,len(ARMS)) for j in [0,1]]+[(7,10)]:
            for k,name in enumerate(['mean_regret','ES99_regret','ES99_harm']):
                delta = draws[:,k,i]-draws[:,k,j]
                out.writerow([ARMS[i],ARMS[j],name,base[k,i]-base[k,j],
                              *np.percentile(delta,[2.5,97.5])])


if __name__=='__main__':
    main()
