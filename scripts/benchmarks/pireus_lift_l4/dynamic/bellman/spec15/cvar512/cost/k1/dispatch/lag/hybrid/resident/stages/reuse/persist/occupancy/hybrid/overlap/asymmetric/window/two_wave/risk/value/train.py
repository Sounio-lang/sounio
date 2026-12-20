"""Fit paired next-batch savings in microseconds. Never read validation inputs."""
import csv
import json
import math
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

widths=[32,58,116,232,464]
controls=['Masked','Lagged']
source=Path(sys.argv[1])
rows=list(csv.DictReader(source.open()))
assert len(rows)==1872 and 'W464' in rows[0] and 'Value' not in rows[0]
lut=json.loads(Path('prior.json').read_text())['lut']
examples=[]
features=None
for row in rows:
    if row['phase']==row['age']=='0':
        features=None
    prev,path=row['transition']
    if features and prev=='B':
        # Every action saw the same batch. Positive labels favor intervention.
        y=[float(row[c])-float(row[f'W{w}']) for c in controls for w in widths]
        examples.append((features,y))
    e,h=int(row['votes']),int(row['hits'])
    de=e-features[0] if features else 0
    dh=h-features[1] if features else 0
    run=features[3]+1 if features and prev==path else 1
    features=(e,h,de,run,lut[h*129+e],dh)

def leaf(rows):
    columns=list(zip(*(y for _,y in rows)))
    expected=list(map(mean,columns))
    # One empirical standard error and 10 us slack against BOTH controls.
    # A decision heuristic, not a confidence bound on correlated batches.
    safe=[mu-stdev(col)/math.sqrt(len(rows))-10 for mu,col in zip(expected,columns)]
    utility=[min(safe[i],safe[5+i]) for i in range(5)]
    best=max(range(5),key=utility.__getitem__)
    return dict(n=len(rows),mean_us=expected,guarded_us=utility,
                score=round(max(0,utility[best])*1000),
                action=widths[best] if utility[best]>0 else 0)

def fit(rows,depth=0):
    n=len(rows)
    if depth==4 or n<16:
        return leaf(rows)
    total=list(map(sum,zip(*(y for _,y in rows))))
    best=0
    split=None
    for j in range(6):
        ordered=sorted(rows,key=lambda r:r[0][j])
        partial=[0.]*len(total)
        for i,(x,y) in enumerate(ordered,1):
            for k,v in enumerate(y):
                partial[k]+=v
            if i<8 or n-i<8 or x[j]==ordered[i][0][j]:
                continue
            gain=sum((n*a-i*t)**2 for a,t in zip(partial,total))/(n*i*(n-i))
            if gain>best:
                best=gain
                split=j,x[j]
    if not split:
        return leaf(rows)
    j,t=split
    return dict(j=j,x=t,left=fit([r for r in rows if r[0][j]<=t],depth+1),
                right=fit([r for r in rows if r[0][j]>t],depth+1))

model=dict(source=sha256(source.read_bytes()).hexdigest(),n=len(examples),
           features=['votes','hits','delta_votes','run','margin','delta_hits'],
           widths=widths,controls=controls,lut=lut,tree=fit(examples))
Path('model.json').write_text(json.dumps(model,indent=1)+'\n')
