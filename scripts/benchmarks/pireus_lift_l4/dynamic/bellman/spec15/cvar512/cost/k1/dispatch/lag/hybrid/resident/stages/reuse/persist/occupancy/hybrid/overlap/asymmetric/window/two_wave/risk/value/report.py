"""Replay feature chronology and check every combination of forced routes and widths."""
import csv, json, sys
from hashlib import sha256
from pathlib import Path
from statistics import mean,median

dev='--dev' in sys.argv
widths=[0,32,58,116,232,464]
modes=range(6) if dev else (0,6)
arms=['Masked','B','Serial','Lagged','D']+([f'W{w}' for w in widths[1:]] if dev else ['Value'])
reps=10 if dev else 12
model=json.loads(Path('model.json').read_text())
def save(name,rows):
    with open(name+'.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        for r in rows:
            out.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})

def predict(x,b):
    if b or dev:
        return 0,0
    t=model['tree']
    while 'j' in t:
        t=t['left' if x[t['j']]<=t['x'] else 'right']
    gain=max(t['guarded_us'])
    action=widths[1+t['guarded_us'].index(gain)] if gain>0 else 0
    assert t['action']==action
    return round(max(0,gain)*1000),action

p=Path(__file__).resolve().parent
for line in Path('protocol.sha').read_text().splitlines():
    digest,name=line.split()
    assert sha256((p/name).read_bytes()).hexdigest()==digest
for line in Path('frozen.sha').read_text().splitlines():
    digest,name=line.split()
    if name!='generateNew':
        assert sha256(Path(name).read_bytes()).hexdigest()==digest
log=Path('value.log').read_text().splitlines()
manifest=Path('tested.sha').read_text()
assert manifest.startswith(Path('value.sha').read_text()) and log[-1]=='PASS'
assert all(line.split()[1]+': OK' in log for line in manifest.splitlines())
new,=[s.split() for s in log if s.startswith('fresh ')]
n=int(new[1])
if not dev:
    seeds=[int(r['seed']) for r in csv.DictReader(open('valuepanel.csv'))]
    assert seeds==sorted(set(seeds)) and len(seeds)==n
    assert set((s-7471104)//1048576 for s in seeds)==set(range(1920,1936))
controls={21835:357,n:int(new[3].split('=')[1])}
expected=[]
for count in controls:
    for u in range(len(arms)):
        expected.append((count,u,0,-1))
        guesses=([0,1]+[0]*5 if u==0 or u>=5 else [0,1] if u==3 else [0] if u==2 else [])
        expected.extend((count,u,g,b) for g in guesses for b in (0,1))
schedule=[(g,d,p,i) for d in (2,4,8,16,32,64) for g in (0,1)
          for p in range(7) for i in range(-3 if g and p else 0,d)]
checks,rows,claims=[],[],{}
full=0
for line in log:
    f=line.split()
    if f[0]=='rollback':
        guess,force,n,u,steps,route,count=map(int,f[1:])
        assert steps==250 and count==controls[n] and count>0
        checks.append((n,u,guess,force))
    if f[0]=='risk':
        m,h,b,score,w,first,final,ns,nw,ctrl=map(int,f[1:])
        assert w in widths and h in (0,1) and b in (0,1)
        if h or w or not b:
            assert first==(0 if h else w or 1488)
        assert final==(first if b else 1488)
        if ctrl:
            full+=1
        else:
            assert m not in claims
            claims[m]=(h,b,score,w,ns,nw)
    if f[0]!='batch':
        continue
    g,d,p,i,pct,align,e,active,path,votes,hits,compact,prev=map(int,f[1:14])
    assert (g,d,p,i)==schedule[len(rows)]
    if p==i==0:
        last=run=0
        prior=(0,0)
    assert last==prev and path in (0,1)
    raw=list(map(float,f[14:]))
    assert len(raw)==len(arms)*reps and min(raw)>0
    t=[median(raw[j:j+reps]) for j in range(0,len(raw),reps)]
    chosen=t[4] if path else t[1]
    best=min(t[4],t[1])
    kind='steady' if i>0 else 'initial' if not p else 'ramp' if g else 'abrupt'
    row=dict(gradual=g,dwell=d,phase=p,age=i,kind=kind,pct=pct/4,aligned=align/4,
             eligible=e,warps=active,votes=votes,hits=hits,compact=compact,
             transition='BD'[prev]+'BD'[path],chosen=chosen,oracle=best,
             selection=chosen-best,score_ns=prior[0],width=prior[1],**dict(zip(arms,t)))
    dv=votes-old_e if run else 0
    dh=hits-old_h if run else 0
    run=run+1 if path==prev else 1
    old_e,old_h,last=votes,hits,path
    after=predict([votes,hits,dv,run,model['lut'][hits*129+votes],dh],path)
    for m in modes:
        w=(widths[m] if dev else prior[1]) if m and not prev and (p or i) else 0
        nw=(widths[m] if dev else after[1]) if m and not path else 0
        assert claims.pop(m)==(prev,path,prior[0],w,after[0],nw)
    prior=after
    rows.append(row)
assert sorted(expected)==sorted(checks) and not claims and full==30*len(modes)
assert len(rows)==len(schedule)==1872
print('PASS',len(checks),'rollback controls',controls,len(rows),'paired batches')
save('batches',rows)
summary=[]
for k in ['all','ramp','BD','BB','DB','DD','BD_real','BB_real','flagged','unflagged','ramp_flagged','initial']:
    group=[r for r in rows if k in ('all',r['kind'],r['transition'])
           or (k==r['transition']+'_real' and (r['phase'],r['age'])!=(0,0))
           or (k=='flagged' and r['width']) or (k=='unflagged' and not r['width'])
           or (k=='ramp_flagged' and r['kind']=='ramp' and r['width'])]
    if not group:
        continue
    def avg(key):
        return mean(r[key] for r in group)
    for name in ['Serial','Lagged','Masked']+arms[5:]:
        t=avg(name)
        summary.append(dict(group=k,arm=name,n=len(group),mean_us=t,Mps=65536/t,
            vs_lagged_us=t-avg('Lagged'),vs_masked_us=t-avg('Masked'),
            selection_us=avg('selection'),total_us=t-avg('oracle'),
            true_flags=sum(name=='Value' and bool(r['width']) and r['transition']=='BD' for r in group),
            false_flags=sum(name=='Value' and bool(r['width']) and r['transition']=='BB' for r in group)))
save('summary',summary)
