"""Panel-by-protocol contrasts from the four-cell crossover."""
import csv
import gzip
import hashlib
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np

src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parents[3]))
from schedule import make,families

def digest(data):
    return hashlib.sha256(data).hexdigest()

def save(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def manifests():
    for line in Path('protocol.sha').read_text().splitlines():
        sha,name=line.split()
        assert digest((src/name).read_bytes())==sha
    manifest=Path('tested.sha').read_text().splitlines()
    log=Path('job.log').read_text().splitlines()
    assert log[-1]=='PASS' and all(log.count(line.split()[1]+': OK')==2 for line in manifest)
    for old,panel in [(Path('../..'),44277),(Path('..'),44507)]:
        for line in (old/'tested.sha').read_text().splitlines():
            sha,name=line.split()
            if name=='ni': continue
            if name=='fresh': name=f'panel{panel}'
            assert f'{sha}  {name}' in manifest
    order=[f'{c}{b}' for b,row in enumerate(['ABDC','BCAD','CDBA','DACB']) for c in row]
    for mark in ['START','END']:
        assert [l.split()[1] for l in log if l.startswith(mark+' ')]==order
    logs={name[:-4]:sha for sha,name in map(str.split,Path('logs.sha').read_text().splitlines())}
    assert list(logs)==order
    return logs

def original(base):
    with (base/'seeds.csv').open() as f:
        ids=[int(r['seed']) for r in csv.DictReader(f)]
    members=defaultdict(list)
    with (base/'members.csv').open() as f:
        for r in csv.DictReader(f):
            members[int(r['sequence'])].append((int(r['seed']),int(r['eligible'])))
    batches=defaultdict(list)
    with (base/'batches.csv').open() as f:
        for r in csv.DictReader(f):
            batches[int(r['sequence'])].append(tuple(int(r[k]) for k in
                ('votes','hits','path','Value_width','Distance_width')))
    return ids,members,batches

def block(name,sha,reference):
    cell=name[0]
    arms,reps=(4,8) if cell in 'AC' else (10,10)
    panel,hot,roll=(44277,330,216) if cell in 'AB' else (44507,322,246)
    ids,members,orig=reference
    raw=gzip.open(name+'.log.gz','rb').read()
    assert digest(raw)==sha
    lines=raw.decode().splitlines()
    assert lines[-1]=='PASS' and f'fresh {len(ids)} eligible={hot} rollback={roll}' in lines
    expected,observed=Counter(),Counter()
    for count,k in [(21835,357),(len(ids),roll)]:
        for u in range(arms):
            expected[0,-1,count,u,250,k]+=1
            if u not in (1,3):
                for guess in (0,1,0,0,0,0,0):
                    for force in (0,1):
                        expected[guess,force,count,u,250,k]+=1
    result=[]
    seen=set()
    pos=full=recorded=0
    plan=[]
    online,replay={},{}
    for line in lines:
        f=line.split()
        if f[0]=='rollback':
            guess,force,count,u,steps,route,k=map(int,f[1:])
            observed[guess,force,count,u,steps,k]+=1
        if f[0]=='sequence':
            assert not online and not replay and pos==len(plan)
            seq,h,c,*indexes=map(int,f[1:])
            assert seq//48==int(name[1]) and seq not in seen and len(indexes)==h+c
            assert [(ids[j],int(i<h)) for i,j in enumerate(indexes)]==members[seq]
            seen.add(seq)
            plan=list(make(seq%48))
            assert len(orig[seq])==len(plan)
            pos=0
            prev=0
        if f[0]=='risk':
            mode,guess,path,score,width,first,last,ns,nw,ctrl=map(int,f[1:])
            if ctrl:
                full+=1
            else:
                assert mode not in online
                online[mode]=(guess,path,score,width)
        if f[0]=='replay':
            mode,guess,path,score,width,ctrl=map(int,f[1:])
            if ctrl:
                recorded+=1
            else:
                assert mode not in replay
                replay[mode]=(guess,path,score,width)
        if f[0]!='batch':continue
        span,dwell,phase,age,pct,align,e,active,path,votes,hits,compact,last=map(int,f[1:14])
        assert (span,dwell,phase,age,pct,align)==plan[pos] and last==prev
        assert set(online)==({5,2} if arms==4 else {5,2,3,4})
        assert replay==(online if arms==10 else {})
        assert all(x[:2]==(prev,path) for x in online.values())
        vw,dw=online[5][3],online[2][3]
        assert (votes,hits,path,vw,dw)==orig[seq][pos]
        timings=list(map(float,f[14:]))
        assert len(timings)==arms*reps and min(timings)>0 and np.isfinite(timings).all()
        v,b,d,z=np.median(np.reshape(timings,(arms,reps)),axis=1)[:4]
        ramp=int(span>0 and age<=0)
        result.append((seq,pos,ramp,v,d,min(b,z),path,vw,dw))
        online.clear()
        replay.clear()
        prev=path
        pos+=1
    assert len(seen)==48 and len(result)==5504 and pos==len(plan) and not online and not replay
    assert observed==expected and (full,recorded)==((60,0) if arms==4 else (120,120))
    print(name,panel,arms,len(result),sum(observed.values()),'PASS')
    return result

def contrasts(a,b,c,d):
    return dict(panel=((c-a)+(d-b))/2,protocol=((b-a)+(d-c))/2,
                interaction=(d-c)-(b-a),diagonal=d-a,
                protocol_44277=b-a,protocol_44507=d-c,
                panel_four=c-a,panel_ten=d-b)

def analyze(data):
    # Use exactly the same paired whole-sequence draws in all four cells.
    weights=np.ones((20001,192))
    rng=np.random.default_rng(44138192)
    for i in range(6):
        weights[1:,np.arange(192)%48//8==i]=rng.multinomial(32,[1/32]*32,size=20000)
    estimates=defaultdict(list)
    seqrows=[]
    table=[]
    def ci(term,metric,x):
        low,high=np.quantile(x[1:],[.025,.975])
        table.append(dict(term=term,metric=metric,estimate=x[0],lower=low,upper=high))
    for cell in 'ABCD':
        sums=np.zeros((192,13))
        assert len(data[cell])==22016
        for seq,pos,r,v,d,o,path,vw,dw in data[cell]:
            sums[seq]+=(1,v,d,r,r*(v-o),r*(d-o),r*(d-v)*(vw==dw),
                        r*(d-v)*(vw!=dw),int(vw>0),int(dw>0),
                        r*(d-v)*(vw>dw)*path,r*(d-v)*(vw>dw)*(1-path),r*(d-v)*(dw>vw))
        assert sums[:,3].sum()==4800 and (sums[:,3]>0).sum()==160
        keys='n value_us distance_us ramps value_regret distance_regret same unequal value_actions distance_actions value_only_BD value_only_BB distance_only'.split()
        for i,row in enumerate(sums):
            seqrows.append(dict(cell=cell,sequence=i,family=list(families)[i%48//8],**dict(zip(keys,row))))
        n,v,d,m,rv,rd,same,unequal,_,_,bd,bb,dist= (weights@sums).T
        assert min(m)>0 and np.allclose(same+unequal,rd-rv)
        assert np.allclose(unequal,bd+bb+dist)
        for k,arr in dict(ramp_excess_us=(rd-rv)/m,change_pct=100*(v/d-1),
                          value_Mps=65536*n/v,distance_Mps=65536*n/d,
                          value_ramp_us=rv/m,distance_ramp_us=rd/m,
                          matched_us=same/m,unmatched_us=unequal/m,
                          value_only_BD=bd/m,value_only_BB=bb/m,distance_only=dist/m).items():
            ci(cell,k,arr)
            estimates[k].append(arr)
    for metric,arr in estimates.items():
        effects=contrasts(*arr)
        assert np.allclose(effects['panel']+effects['protocol'],effects['diagonal'])
        for term,x in effects.items():
            ci(term,metric,x)
    save('sequences',seqrows)
    save('estimates',table)

def run():
    logs=manifests()
    old=original(Path('../..'))
    new=original(Path('..'))
    assert set(old[0]).isdisjoint(new[0])
    data=defaultdict(list)
    for name,sha in logs.items():
        data[name[0]].extend(block(name,sha,old if name[0] in 'AB' else new))
    for left,right in ('AB','CD'):
        assert [(r[:3],r[-3:]) for r in data[left]]==[(r[:3],r[-3:]) for r in data[right]]
    analyze(data)

if __name__=='__main__':
    run()
