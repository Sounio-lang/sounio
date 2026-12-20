"""Train only on prior completed schedules. Each example predicts the next route."""
import csv, hashlib, json, sys
from pathlib import Path

dev=Path(sys.argv[1])
table=[tuple(map(float,line.split()[1:])) for line in Path('policy').read_text().splitlines()
       if line.startswith('65536 ')]
def margin(e,w):
    def dist(pair):
        return round(10000*((pair[0]-e/128)**2+(pair[1]-w/4)**2))
    return min(dist(p) for p in table if p[2]>0)-min(dist(p) for p in table if p[2]<=0)

lut=[margin(e,w) for w in range(5) for e in range(129)]
samples=[]
sources={}
for i,d in enumerate([dev,dev.parent,dev.parent.parent]):
    file=d/'batches.csv'
    sources[str(i)]=hashlib.sha256(file.read_bytes()).hexdigest()
    for row in csv.DictReader(file.open()):
        if row['phase']==row['age']=='0':
            state=None
        last,current=row['transition']
        if state and last=='B':
            samples.append((state,int(current=='D')))
        e,w=int(row['votes']),int(row['hits'])
        age=state[3]+1 if state and last==current else 1
        state=(e,w,e-state[0] if state else 0,age,lut[w*129+e],w-state[1] if state else 0)

# Relative microseconds in ns units, B hits and B misses vs Lagged (43552).
cost={0:(0,0),32:(138944,-393265),232:(90562,-332280)}
def actions(score):
    def loss(w):
        return (100000-score)*cost[w][0]+score*cost[w][1]
    return [min(choices,key=loss) for choices in ((0,32),(0,232),(0,32,232))]

def train(rows,depth=0):
    n=len(rows)
    k=sum(y for _,y in rows)
    best=0.0
    cut=None
    if depth<5 and k>=3:
        for j in range(6):
            a=b=0
            for x in sorted(set(v[j] for v,_ in rows)):
                group=[y for v,y in rows if v[j]==x]
                a+=len(group)
                b+=sum(group)
                if min(a,n-a)<10:
                    continue
                gain=b*b/a+(k-b)**2/(n-a)-k*k/n
                if gain>best+1e-9:
                    best=gain
                    cut=j,x
    if cut is None:
        score=round(100000*(k+1)/(n+2))
        return dict(n=n,k=k,score=score,widths=actions(score))
    j,x=cut
    return dict(j=j,x=x,left=train([r for r in rows if r[0][j]<=x],depth+1),
                right=train([r for r in rows if r[0][j]>x],depth+1))

model=dict(sources=sources,features=['votes','hits','delta_votes','run','margin','delta_hits'],
           cost_ns=cost,lut=lut,tree=train(samples))
Path('model.json').write_text(json.dumps(model,indent=1)+'\n')
print(len(samples),sum(y for _,y in samples))
