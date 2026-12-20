"""Verify the frozen eight-condition experiment and estimate paired contrasts."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys, csv, gzip, hashlib
import numpy as np

src=Path(__file__).resolve().parent
root=Path.cwd()
panels=(44277,44507)
stages=('setup','first_wave','startD_join','resume','retryD','finishD','probe_overlap','profile_total')
sensors=('sm_MHz','memory_MHz','power_W','temperature_C','util_pct')
order=(0,1,7,2,6,3,5,4)

def save(name,data):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def traces(panel):
    parent=Path('../../..') if panel==44277 else Path('../..')
    result={}
    members=defaultdict(list)
    with (parent/'seeds.csv').open() as f:
        ids=[int(r['seed']) for r in csv.DictReader(f)]
    with (parent/'members.csv').open() as f:
        for r in csv.DictReader(f):
            members[int(r['sequence'])].append((int(r['seed']),int(r['eligible'])))
    with (parent/'batches.csv').open() as f:
        last=None
        for r in csv.DictReader(f):
            seq=int(r['sequence'])
            if seq!=last:
                tick=prev=band=0
                last=seq
            path=int(r['path'])
            if prev==path==0 and int(r['Value_width'])==232 and int(r['Distance_width'])==0:
                result[seq,tick]=(int(r['ramp']),int(r['votes']),int(r['hits']),band)
            tick+=1
            prev=path
            band=232 if not path and int(r['hits'])==4 and 91<=int(r['votes'])<=97 else 0
    aux={}
    for line in Path('aux'+str(panel)).read_text().splitlines():
        s,t,band,shuffled,i=map(int,line.split())
        assert band==result[s,t][3] and i==len(aux)
        aux[s,t]=(shuffled,band,i)
    assert set(aux)==set(result)
    assert sum(v[0] for v in aux.values())==sum(v[1] for v in aux.values())
    return result,aux,ids,members

def check():
    log=Path('job.log').read_text().splitlines()
    assert log[-1]=='PASS'
    for line in Path('protocol.sha').read_text().splitlines():
        digest,name=line.split()
        assert sha((src/name).read_bytes())==digest
    tested=Path('tested.sha').read_text().splitlines()
    for line in Path('../tested.sha').read_text().splitlines():
        if line.split()[1] not in ('run4','run10'):
            assert line in tested
    for line in tested:
        digest,name=line.split()
        assert log.count(name+': OK')==2
        if name.startswith('aux'):
            assert sha(Path(name).read_bytes())==digest
    hashes={name:digest for digest,name in map(str.split,Path('logs.sha').read_text().splitlines())}
    def read(name):
        raw=gzip.open(name+'.gz','rb').read()
        assert sha(raw)==hashes[name]
        return raw.decode().splitlines()
    samples=[]
    for line in read('sensors.csv'):
        stamp,*vals=line.split(',')
        ts=datetime.strptime(stamp,'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc)
        samples.append([round(ts.timestamp()*1e6),*map(float,vals)])
    telemetry=np.array(samples)
    clock=telemetry[:,0]
    assert np.isfinite(telemetry).all() and np.all(np.diff(clock)>=0)
    print('Sensor records',len(clock),'median period ms',np.median(np.diff(clock))/1000)
    data=[]
    for panel in panels:
        original,aux,ids,members=traces(panel)
        seen=set()
        for block in range(4):
            lines=read(f'{panel}-{block}.log')
            assert lines[-1]=='PASS'
            checks=Counter()
            for count,k in [(21835,357),(len(ids),216 if panel==44277 else 246)]:
                for u in range(10):
                    checks[0,-1,count,u,250,k]+=1
                    if u not in (1,3):
                        for guess in [0,1,0,0,0,0,0]:
                            for force in (0,1):
                                checks[guess,force,count,u,250,k]+=1
            positions=set()
            sequences=set()
            for line in lines:
                f=line.split()
                if f[0]=='rollback':
                    guess,force,count,u,steps,route,k=map(int,f[1:])
                    checks[guess,force,count,u,steps,k]-=1
                if f[0]=='sequence':
                    seq,h,c,*indexes=map(int,f[1:])
                    assert seq//48==block and seq not in sequences
                    sequences.add(seq)
                    assert [(ids[j],int(i<h)) for i,j in enumerate(indexes)]==members[seq]
                if f[0]=='exact':
                    key=tuple(map(int,f[1:]))
                    assert key==(seq,tick) and key not in seen and positions==set(range(8))
                    seen.add(key)
                    positions.clear()
                if f[0]!='cell':continue
                s,tick,pos,cell,width,votes,hits,start,stop=map(int,f[1:10])
                assert s==seq and pos==len(positions) and pos not in positions
                positions.add(pos)
                ramp,v,h,band=original[s,tick]
                assert (votes,hits)==(v,h)
                shuffled,real,index=aux[s,tick]
                assert cell==(order[pos]+index)%8 and width==(real if cell&1 else shuffled)
                repeat=10 if cell&2 else 8
                raw=np.array(f[10:],float).reshape(2,repeat+8)
                assert np.isfinite(raw).all() and np.all(raw[:,:repeat]>0)
                np.testing.assert_allclose(raw[:,repeat:repeat+6].sum(axis=1),raw[:,-1],atol=.02)
                lo,hi=clock.searchsorted([start,stop])
                assert stop>start and clock[0]<=start<=stop<=clock[-1]
                readings=telemetry[lo:hi,1:].mean(axis=0) if hi>lo else [np.nan]*5
                row=dict(panel=panel,seq=s,tick=tick,ramp=ramp,cell=cell,arms=10 if cell&4 else 4,
                         reps=repeat,load='real' if cell&1 else 'shuffled',width=width,position=pos,
                         start_us=start,stop_us=stop,samples=hi-lo,**dict(zip(sensors,readings)))
                med=np.median(raw[:,:repeat],axis=1)
                row.update(w232=med[0],w0=med[1],cost=med[0]-med[1])
                for j,name in enumerate(stages):
                    row[name+'_232']=raw[0,repeat+j]
                    row[name+'_0']=raw[1,repeat+j]
                    row[name]=raw[0,repeat+j]-raw[1,repeat+j]
                data.append(row)
            assert len(sequences)==48 and not any(checks.values()) and not positions
        assert seen==set(original)
    assert len(data)==2939*8 and sum(r['ramp'] for r in data)==803*8
    print('PASS',len(data),'cells, 1952 rollback controls, missing telemetry windows',
          sum(r['samples']==0 for r in data))
    save('observations',data)
    return data

def design():
    terms=['average','arms','reps','load','arms:reps','arms:load','reps:load','arms:reps:load']
    factors={'arms':4,'reps':2,'load':1}
    matrix=[]
    for term in terms:
        names=[] if term=='average' else term.split(':')
        coeff=np.ones(8)
        for name in names:
            coeff*=np.where(np.arange(8)&factors[name],1,-1)
        matrix.append(coeff*2**len(names)/8)
    return terms,np.array(matrix)

def analyze(rows):
    rng=np.random.default_rng(44733)
    w=np.ones((20001,192))
    for i in range(6):
        w[1:,np.arange(192)%48//8==i]=rng.multinomial(32,[1/32]*32,size=20000)
    terms,matrix=design()
    summary=[]
    effects=[]
    def stats(v):
        lo,hi=np.quantile(v[1:],[.025,.975])
        return dict(mean=v[0],lower=lo,upper=hi)
    for scope in ['all','ramps','44277','44507']:
        subset=[r for r in rows if scope=='all' or (scope=='ramps' and r['ramp']) or str(r['panel'])==scope]
        idx=np.array([r['seq']*8+r['cell'] for r in subset])
        def totals(values):
            return w@np.bincount(idx,weights=values,minlength=192*8).reshape(192,8)
        n=totals(np.ones(len(idx)))
        assert np.all(n==n[:,0:1]) and n.min()>0
        metrics=['cost','w232','w0',*stages,*sensors]
        if scope=='all':
            metrics += [s+'_'+b for s in stages for b in ['232','0']]
        for metric in metrics:
            values=np.array([r[metric] for r in subset])
            valid=np.isfinite(values)
            means=totals(np.nan_to_num(values))/(n if valid.all() else totals(valid.astype(float)))
            for j in range(8):
                summary.append(dict(scope=scope,metric=metric,arms=10 if j&4 else 4,
                                    reps=10 if j&2 else 8,load='real' if j&1 else 'shuffled',
                                    n=int(sum(valid&(idx%8==j))),**stats(means[:,j])))
            contrast=means@matrix.T
            for j,term in enumerate(terms):
                effects.append(dict(scope=scope,metric=metric,term=term,**stats(contrast[:,j])))
        if scope in ('all','ramps'):
            means=totals(np.array([r['cost'] for r in subset]))/n
            effects.append(dict(scope=scope,metric='cost',term='corner_7_minus_0',**stats(means[:,7]-means[:,0])))
    save('cells',summary)
    save('effects',effects)

if __name__=='__main__':
    analyze(check())
