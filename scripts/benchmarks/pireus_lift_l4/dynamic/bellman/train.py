"""Frozen finite horizon regression trees. No test files opened."""
import json
import hashlib
from pathlib import Path
import numpy as np

def features(rows, rich):
    var = rows[:,6,None]
    _,tr,det,held,inn,grad = rows[:,11:].reshape(-1,7,6).transpose(2,0,1)
    assert np.all((tr>0)&(tr<2**29))
    x = {**{f'rho{k}':32*det>=k*tr**2 for k in range(1,8)},
         **{f'energy{k}':tr>=k*var for k in (32,128,512,2048)},
         **{f'var{k}':np.broadcast_to(var>=k,tr.shape) for k in (64,512,4096)}}
    if rich:
        x.update({**{f'held{k}':held>=256*k*var for k in (48,64,128,256,512)},
                  **{f'inn{k}':inn>=k*var for k in (1,4,16,64,256)},
                  **{f'grad{k}':grad>=k*tr for k in (1,2,4,8,16)}})
    return x

def fit(x,y,mask,depth=3):
    best = None
    if depth and mask.sum()>=60:
        for name,test in x.items():
            a,b = mask&~test,mask&test
            if min(a.sum(),b.sum())<30:
                continue
            cost = a.sum()*y[a].var()+b.sum()*y[b].var()
            if best is None or cost<best[0]:
                best = cost,name,a,b
    if best is None:
        return int(np.rint(256*y[mask].mean()))
    _,name,a,b = best
    return [name,fit(x,y,a,depth-1),fit(x,y,b,depth-1)]

def predict(tree,x):
    if isinstance(tree,int):
        return tree
    name,left,right=tree
    return np.where(x[name],predict(right,x),predict(left,x))

def backward(rows,rich,bellman):
    f = features(rows,rich)
    rm = np.sqrt(rows[:,11::6]/250)
    future = rm[:,6]
    trees = {}
    for j in reversed(range(6)):
        x = {k:v[:,j] for k,v in f.items()}
        eligible = rows[:,7]<=10+j
        target = rm[:,j]-(future if bellman else rm[:,j+1])
        tree = fit(x,np.clip(target,-16,16),eligible)
        trees[10+j] = tree
        future = np.where(predict(tree,x)>0,future,rm[:,j])
    return trees

if __name__=='__main__':
    assert hashlib.sha256(Path('dev.csv').read_bytes()).hexdigest()=='c4a737ffaf72d934e2da2439986533d64c9d98e59abbfdeb00ccfe4a0e52e8ff'
    data = np.loadtxt('dev.csv',delimiter=',',dtype=np.int64)
    panels = [8,9,10,11,*range(24,52)]
    assert set(data[:,0])==set(panels)
    assert len(set(map(tuple,data[:,[1,5]])))==len(data)
    models = {}
    for size in (1,2,4,8):
        rows = data[np.isin(data[:,0],panels[:4*size])]
        print(size,len(rows),(16-rows[:,7]).sum())
        for rich in (0,1):
            for bell in (0,1):
                name = f"{size}{'R' if rich else 'G'}{'B' if bell else 'M'}"
                models[name] = backward(rows,rich,bell)
    Path('models.json').write_text(json.dumps(models,sort_keys=True,indent=1)+'\n')
