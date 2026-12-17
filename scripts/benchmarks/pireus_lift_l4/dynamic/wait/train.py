"""Train only from the archived development table. All splits use prefix data."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def features(d):
    f = d[:,19:61].reshape(-1,7,6)
    t = np.broadcast_to(np.arange(10,17),f.shape[:2])
    tr,det = f[:,:,4],f[:,:,5]
    var = d[:,6,None]
    return {**{f'age{k}':t>=k for k in range(11,16)},
            **{f'rho{k}':32*det>=k*tr**2 for k in range(1,8)},
            **{f'energy{k}':tr>=k*var for k in (32,128,512,2048)},
            **{f'var{k}':np.broadcast_to(var>=k,t.shape) for k in (64,512,4096)}}


def predict(tree,X):
    if isinstance(tree,int):
        return tree
    feat,left,right = tree
    return np.where(X[feat],predict(right,X),predict(left,X))


def fit(d,depth,minimum,clip):
    allowed = np.arange(10,16)>=d[:,17,None]
    rm = np.sqrt(d[:,19:61].reshape(-1,7,6)[:,:,1]/250)
    y = np.clip(-np.diff(rm,axis=1)[allowed],-clip,clip)
    X = {k:v[:,:6][allowed] for k,v in features(d).items()}

    def build(mask,level):
        value = int(np.rint(256*y[mask].mean()))
        if level==0:
            return value
        best = None
        for key,x in X.items():
            a,b = mask&~x,mask&x
            if min(a.sum(),b.sum())<minimum:
                continue
            loss = a.sum()*y[a].var()+b.sum()*y[b].var()
            if best is None or loss<best[0]:
                best = loss,key,a,b
        if best is None:
            return value
        _,key,a,b = best
        return [key,build(a,level-1),build(b,level-1)]

    return build(np.ones(len(y),dtype=bool),depth)


def stop(tree,d):
    score = predict(tree,features(d))
    eligible = np.arange(10,17)>=d[:,17,None]
    return (eligible & ((score<=0)|(np.arange(10,17)==16))).argmax(axis=1)


if __name__=='__main__':
    path = Path(sys.argv[1])
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='ed016b41520ce1a4a2155233dd08c42e564fc698f7fe337646ca3484a415071c'
    d = np.loadtxt(path,delimiter=',',dtype=np.int64)
    assert set(d[:,0])==set(range(8,12))
    d = d[d[:,7]==3]
    rm = np.sqrt(d[:,19:61].reshape(-1,7,6)[:,:,1]/250)
    cv = []
    for depth in (1,2,3):
        for minimum in (30,60):
            for clip in (4,16,64,512):
                chosen = np.zeros(len(d),dtype=int)
                for p in range(8,12):
                    test = d[:,0]==p
                    tree = fit(d[~test],depth,minimum,clip)
                    chosen[test] = stop(tree,d[test])
                regret = rm[np.arange(len(d)),chosen]-rm.min(1)
                cv.append((float(regret.mean()),depth,minimum,clip))
    _,depth,minimum,clip = min(cv)
    tree = fit(d,depth,minimum,clip)
    print(json.dumps(dict(sha256=sha,events=len(d),eligible=int((16-d[:,17]).sum()),
                          grid=sorted(cv),tree=tree),indent=2))
