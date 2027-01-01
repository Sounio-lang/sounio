"""Paired RMSE on unique cases only. Inputs are three integer SSEs and action."""
import csv
import sys
from pathlib import Path
import numpy as np

def interval(a):
    return [f"{x:.9g}" for x in np.quantile(a, [.025, .975])]

def score(panels, name, n, scale):
    rng = np.random.default_rng(59273)
    for p in panels:
        assert p.ndim == 2 and p.shape[1] == 4 and np.all(p[:,:3] >= 0)
        assert np.isin(p[:,3], [-1,0,1]).all()
    cases = np.vstack(panels)
    denom = n * len(cases) * scale**2
    rmse = np.sqrt(cases[:,:3].sum(0) / denom)
    sums = np.zeros((50000,3))
    for panel in panels:
        sse = panel[:,:3].astype(float)
        for i in range(0,50000,100):
            # Resample the same records for all predictors.
            idx = rng.integers(len(panel),size=(100,len(panel)),dtype=np.int32)
            for j in range(3):
                sums[i:i+100,j] += np.take(sse[:,j],idx).sum(1)
    draws = np.sqrt(sums/denom)
    prefix = [name,len(cases),n,int((cases[:,3]==-1).sum()),int((cases[:,3]==1).sum())]
    for j, label in enumerate(["H16K1","Fixed16","Last"]):
        yield prefix+[label,f"{rmse[j]:.9g}",*interval(draws[:,j])]
        if j:
            yield prefix+["H16K1-"+label,f"{rmse[0]-rmse[j]:.9g}",*interval(draws[:,0]-draws[:,j])]

if __name__ == "__main__":
    out = csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["condition","cases","length","rollbacks","accepted","contrast","rmse_or_delta","lo","hi"])
    for kind in sys.argv[1:]:
        panels = [np.loadtxt(Path(kind)/str(c)/"scores",dtype=np.int64) for c in range(5)]
        if kind == "bold":
            assert all(np.array_equal(p,panels[0]) for p in panels) and len(panels[0])==26
            out.writerows(score(panels[:1],kind,146,128))
        else:
            assert [len(p) for p in panels] == ([4096]*5 if kind=="novel" else [13692,13555,13588,13494,13648])
            out.writerows(score(panels,kind,250,1))
