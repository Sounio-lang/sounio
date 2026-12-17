"""Validate logs and summarize the predeclared paired experiment (Python + NumPy).
Run inside the output directory. --primary checks the first allocation alone.
"""
import csv
import hashlib
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

primary = '--primary' in sys.argv
names = ['time1'] if primary else ['dev','time1','time2','time3','extra','stress','twins','checks']
expected = dict(dev=44,time1=48,time2=48,time3=48,extra=16,stress=128,twins=60,checks=32)
frozen = Path(__file__).with_name('confirmation.txt').read_text()
scores={}
timings=defaultdict(list)
validation=[]
setup=[]
lots={}
def save(name,header,rows):
    with open(name+'.csv','w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(header.split())
        out.writerows(rows)

for name in names:
    logs=Path(name+'.log').read_text().splitlines()
    job=int(logs[0].split('=')[1])
    assert len([l for l in logs if l=='DYNAMIC_PASS'])==expected[name]
    assert not any('DIFF' in line or 'FAIL' in line for line in logs)
    raw=Path(name+'.csv').read_bytes()
    if name in ('time2','time3'):
        assert raw==Path('time1.csv').read_bytes()
    cases=records=forks=rolls=0
    position=0
    seen=set()
    for line in logs[3:]:
        parts=line.split()
        if line.startswith('TABLE '):
            table=tuple(map(int,parts[1:]))
        elif line.endswith('  table'):
            if table[0]==1 and table[1]==0:
                assert parts[0] in frozen
            assert lots.setdefault(table,parts[0])==parts[0]
        elif line.endswith(('  oracle','  host','  dyn.ptx')):
            assert parts[0] in frozen
        elif line.startswith('CASE '):
            panel,scene,n,noise,mode,timed,rev=map(int,parts[1:])
            assert (panel,scene,n,noise)==table
            assert line not in seen
            seen.add(line)
            count=250 if n==4000 else 256
            lanes=1000000//n if timed else count
            fields=(job,n,mode)
            cases+=1
            records+=368*lanes*(1+timed)
            groups=set()
            fork_windows=[]
        elif parts[0]=='REG_LOCAL':
            regs,local=map(int,parts[1:])
        elif parts[0]=='SETUP_NS':
            prep=int(parts[1])
        elif parts[0]=='GRAPH_NS':
            capture=int(parts[1])
        elif parts[0]=='H2D_D2H_NS' and timed:
            setup.append([job,n,noise,mode,rev,regs,local,prep,capture,*map(int,parts[1:])])
        elif parts[0] in ('REPLAY','ASYNC'):
            t,device,wall,submit=map(int,parts[1:])
            assert (t,parts[0]) not in groups and 0<=t<23 and min(device,wall,submit)>0
            groups.add((t,parts[0]))
            if t>=2 and timed:
                timings[fields+(parts[0],)].append([device,wall,submit])
        elif parts[0]=='FORK_PASS':
            fork_windows.append(int(parts[1]))
            forks+=lanes
        elif line=='DYNAMIC_PASS':
            assert len(groups)==23*(1+timed)
            assert fork_windows==([9,14] if mode%8==4 else [])
        elif line.endswith('  score'):
            if not rev:
                start=position
                for _ in range(count):
                    position=raw.index(b'\n',position)+1
                piece=raw[start:position]
                scores[panel,scene,mode,n,noise]=piece
            piece=scores[panel,scene,mode,n,noise]
            assert hashlib.sha256(piece).hexdigest()==parts[0]
            rejections=[int(x.split(b',')[41]) for x in piece.splitlines()]
            rolls+=sum(rejections[i%count] for i in range(lanes))*(1+timed)
    assert position==len(raw) and cases==expected[name]
    validation.append((job,name,cases,records,forks,rolls,(records+forks)*32))
save('validation','job suite cases records fork_records rollbacks words',validation)

save('setup','job steps noise mode reverse registers local_bytes setup_ns capture_ns upload_ns audit_read_ns',setup)
profile=[]
rates=defaultdict(list)
for (job,n,v,path),values in sorted(timings.items()):
    assert len(values)==84
    device,wall,submit=np.median(values,axis=0)
    profile.append((job,n,v,path,device,wall,submit,16e6/wall))
    rates[n,v,path].append(16e6/wall)
save('profile','job steps variant method device_ns wall_ns submit_ns Gsteps_s',profile)
save('throughput','steps variant method low median high vs_V1',
     [(n,v,m,min(r),np.median(r),max(r),np.median(r)/np.median(rates[n,1,m]))
      for (n,v,m),r in sorted(rates.items())])
groups=defaultdict(list)
for (panel,scene,mode,n,noise),piece in scores.items():
    for line in piece.decode().splitlines():
        f=line.split(',')
        assert list(map(int,f[:3]))==[panel,scene,mode] and list(map(int,f[4:6]))==[n,noise]
        # Exclude the 64-bit fingerprints and event string from floating-point math.
        groups[panel,scene,mode].append(f)
data={}
for k,g in groups.items():
    g.sort(key=lambda f:int(f[3]))
    assert len(g)==1012 and len({f[3] for f in g})==1012
    data[k]=np.array([list(map(int,f[:48]+f[54:])) for f in g],dtype=np.int64)
    if k[2]<32:
        assert np.all(data[k][:,41]==(0 if k[1]==7 else 2))
        assert not data[k][:,42].any()
if not primary:
    assert len(groups)==11+6+4+32+15+8
    for a,b,col in ((3,9,50),(4,9,51),(3,11,52),(4,10,53)):
        for v in range(5):
            for left,right in zip(groups[1,a,v],groups[1,b,v]):
                assert left[3]==right[3] and left[col]==right[col]
    assert set(data[0,0,4][:,3]).isdisjoint(data[1,0,4][:,3])
    print('TWIN_PASS 4 x 5 x 1012')

def rm(x,n):
    return np.sqrt(x.sum(dtype=np.float64)/np.sum(n,dtype=np.float64))

metrics=[]
for (panel,scene,v),x in sorted(data.items()):
    for label,mask in [('all',x[:,4]>0),('1x',x[:,5]==0),('8x',x[:,5]==1)]:
        y=x[mask]
        for r in (2,3,4):
            a,b,c,d,e,f=y[:,7+6*r:13+6*r].T
            width=y[:,4]
            ages=y[:,48+r] if r<4 and v%8 in (2,3,4) else np.full(len(y),-1)
            valid=ages[ages>=0]
            metrics.append((panel,scene,v,label,'ABC'[r-2],len(y),rm(a,len(y)*32),
                rm(b-a,len(y)*32),rm(c-b,len(y)*186),rm(c,len(y)*250),
                rm(d,width),rm(e,width*4),rm(f,width*(76 if r!=3 else 60)) if scene!=5 else '',
                len(valid),np.median(valid) if len(valid) else ''))
save('errors','panel scene mode noise return streams probe next32 tail186 first250 window four later recognized median_age',metrics)

def paired(x,left,right,mask):
    x=x[mask]
    pair=np.stack([left[mask],right[mask]],axis=1)
    rng=np.random.default_rng(39574)
    sums=np.zeros((10000,2),dtype=np.int64)
    for combo in np.unique(x[:,4:7],axis=0):
        idx=np.flatnonzero((x[:,4:7]==combo).all(axis=1))
        pick=rng.choice(idx,size=(10000,len(idx)),replace=True)
        sums+=pair[pick].sum(axis=1)
    base,recall=np.sqrt(pair.mean(axis=0)/250)
    interval=np.quantile(100*(1-np.sqrt(sums[:,1]/sums[:,0])),[.025,.975])
    delta=np.quantile(np.sqrt(sums[:,0]/(250*len(x)))-np.sqrt(sums[:,1]/(250*len(x))),[.025,.975])
    return [len(x),base,recall,100*(1-recall/base),*interval,*delta,int((pair[:,0]!=pair[:,1]).sum())]

comparisons=[]
for panel,scene,v in sorted(data):
    if v%8!=4 or (panel,scene,v-1) not in data: continue
    x=data[panel,scene,v]
    ref=data[panel,scene,v-1]
    assert np.array_equal(x[:,3:7],ref[:,3:7])
    for r in (2,3,4):
        idx=9+6*r
        for fork in (True,False):
            if fork and r==4: continue
            left=x[:,35+r] if fork else ref[:,idx]
            for noise,mask in [('all',x[:,4]>0),('1x',x[:,5]==0),('8x',x[:,5]==1)]:
                if noise!='all' and (panel,scene,v,r)!=(1,0,4,3): continue
                if (panel,scene,v)==(1,0,4) or (r==3 and noise=='all'):
                    comparisons.append([panel,scene,v,'ABC'[r-2],int(fork),noise,
                        *paired(x,left,x[:,idx],mask)])
save('paired','panel scene recall_mode return fork noise n refit recall gain_pct low high delta_low delta_high changed',comparisons)
actions=[]
for (p,s,v),x in sorted(data.items()):
    width={1:16,2:64,3:16,4:64}.get(s)
    duration=2*width*x[:,4] if width else None
    actions.append((p,s,v,*x[:,39:46].sum(axis=0),int((x[:,44]>0).sum()),
        rm(x[:,46],duration) if width else '',rm(x[:,47],duration) if width else '',
        x[:,48].sum(),*(sum(x[:,i]>=0) for i in (52,53))))
save('actions','panel scene mode recalls_A recalls_B rolls off_spike promotions false_promotions slot1_windows false_streams latent observed wrong_session restored1 restored2',actions)
print('AUDIT_PASS',sum(x[-1] for x in validation))

# Exploratory decomposition. Keep the predeclared 250-sample comparison intact.
x=data[1,0,4]
ref=data[1,0,3]
assert np.array_equal(ref[:,25],x[:,25])
assert np.array_equal(x[:,38],ref[:,27])
assert np.array_equal(x[:,37],ref[:,21])
subsets=[('all',x[:,4]>0),('switch',x[:,40]==1),('no_switch',x[:,40]==0)]
for col,label in [(4,'steps'),(5,'stress'),(6,'amp')]:
    subsets.extend((f'{label}_{value}',x[:,col]==value) for value in np.unique(x[:,col]))
breakdown=[]
for label,mask in subsets:
    aa=x[mask,38]
    bb=x[mask,27]
    prefix=x[mask,25]
    assert np.all(aa>=prefix) and np.all(bb>=prefix)
    a=rm(aa-prefix,len(aa)*218)
    b=rm(bb-prefix,len(bb)*218)
    breakdown.append([label,len(aa),int(sum(bb<aa)),int(sum(bb==aa)),int(sum(bb>aa)),
                      rm(aa,len(aa)*250),rm(bb,len(bb)*250),100*(1-np.sqrt(bb.sum()/aa.sum())),
                      100*prefix.sum()/aa.sum(),a,b,100*(1-b/a),100*(1-np.sqrt(prefix.sum()/aa.sum()))])
save('decomposition','subset n better tied worse refit250 recall250 gain250_pct refit_probe_SSE_pct refit_suffix recall_suffix gain_suffix_pct ceiling_pct',breakdown)
phases=[]
for (p,s,v),g in sorted(groups.items()):
    if s>4 or v not in (1,3,4,19,20):
        continue
    # Separate promotion events from distinct affected streams. The second
    # plateau can start with a session already changed by the first.
    length={0:0,1:16,2:64,3:16,4:64}[s]
    windows=[(8,8+length),(152,152+length),(80,144),(144,224),(224,288),(288,368)]
    for label,(start,end) in zip(['false1','false2','B1','A2','B3','C4'],windows):
        if start==end:
            continue
        ages=[]
        events=0
        for line in g:
            times=[int(ev[:-1]) for ev in line[49].split(';') if ev.endswith('p')]
            hits=[t-start for t in times if start<=t<end]
            events+=len(hits)
            if hits:
                ages.append(min(hits))
        phases.append([p,s,v,label,events,len(ages),np.median(ages) if ages else ''])
save('promotion','panel scene mode phase events affected median_age',phases)
