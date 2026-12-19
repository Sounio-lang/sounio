"""Replay the control decisions independently and match the parent benchmark."""
import csv
from pathlib import Path
from statistics import median
from collections import Counter
import sys

arms = ('B','D','Host128','Host4','GPU4','Hybrid')
parent=Path(sys.argv[1]) if len(sys.argv)>1 else Path('..')
table=[list(map(float,row.split()[1:])) for row in (parent/'../../policy').read_text().splitlines()
       if row.startswith('65536 ')]
assert len(table)==38


def gain(e,w,n):
    return min(table,key=lambda p:(p[0]-e/n)**2+(p[1]-32*w/n)**2)[2]


def write(name,rows):
    with open(name,'w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def replay():
    old=(parent/'hybrid.log').read_text().splitlines()
    assert old[0]=='JOB=43046' and old[-1]=='PASS'
    old=[line.split() for line in old if line.startswith('batch ')]
    hashes=set((parent/'hybrid.sha').read_text().splitlines()[1:])
    assert hashes.issubset(set(Path('resident.sha').read_text().splitlines()))
    lines=Path('resident.log').read_text().splitlines()
    assert lines[-1]=='PASS'
    ctrl=Counter()
    history={}
    rows=[]
    for line in lines:
        f=line.split()
        if f[0]=='rollback':
            n,u,path,count=map(int,f[1:])
            assert (n,count) in ((21835,357),(688,11)) and path in (0,1)
            ctrl[n,u]+=1
        if f[0]!='batch':
            continue
        prior=old[len(rows)]
        assert prior[1:9]==f[1:9]
        gradual,d,phase,i,pct4,group4,e,w=map(int,f[1:9])
        path=list(map(int,f[9:15]))
        votes,hits,escalate=map(int,f[15:18])
        # Parent S4 is index six among nine arms, third among five sentinels.
        assert prior[24:27]==f[15:18]
        assert path[:3]==list(map(int,prior[9:12])) and path[5]==int(prior[15])
        assert path[3]==path[4]==(gain(votes,hits,128)>0)
        assert escalate==(path[4]!=history.get((gradual,d),0))
        assert path[5]==(path[2] if escalate else path[4])
        delta=gain(e,w,65536)
        history[gradual,d]=int(delta>20 or (delta>=-20 and path[5]))
        times=list(map(float,f[18:]))
        assert len(times)==54 and min(times)>0
        med=[median(times[j:j+9]) for j in range(0,54,9)]
        kind='initial' if phase==i==0 else 'steady' if i>0 else (
            'grouping' if phase in (3,5) else 'density')
        row=dict(mode='gradual' if gradual else 'abrupt',dwell=d,phase=phase,age=i,
                 kind=kind,percent=pct4/4,grouped=group4/4,eligible=e,warps=w,
                 votes=votes,hits=hits,escalate=escalate,oracle=min(med[:2]))
        for u,a in enumerate(arms):
            row[a+'_path']=path[u]
            row[a]=med[u]
            row[a+'_selection']=med[path[u]]-row['oracle']
            row[a+'_residual']=med[u]-med[path[u]]
        rows.append(row)
    assert len(old)==len(rows)==1872
    assert all(ctrl[n,u]==2 for n in (21835,688) for u in range(6))
    return rows


def summarize(rows):
    results=[]
    def group(mode,d,kind,rs):
        n=len(rs)
        base=sum(r['oracle'] for r in rs)
        ref=sum(r['Host128'] for r in rs)
        for a in arms:
            t=sum(r[a] for r in rs)
            sel=sum(r[a+'_selection'] for r in rs)
            residual=sum(r[a+'_residual'] for r in rs)
            assert abs(t-base-sel-residual)<1e-5
            rec=dict(mode=mode,dwell=d,kind=kind,arm=a,batches=n,
                     Mps=n*65536/t,mean_us=t/n,median_us=median(r[a] for r in rs),
                     gain_pct=100*(ref/t-1),excess_pct=100*(t/base-1),
                     regret_us=(t-base)/n,selection_us=sel/n,residual_us=residual/n,
                     slower_path=sum(r[a+'_selection']>0 for r in rs),
                     escalations=sum(r['escalate'] for r in rs) if a=='Hybrid' else '')
            results.append({k:round(v,5) if isinstance(v,float) else v for k,v in rec.items()})
    for mode in ('all','abrupt','gradual'):
        for d in (0,2,4,8,16,32,64):
            seq=[r for r in rows if mode in ('all',r['mode']) and d in (0,r['dwell'])]
            group(mode,d,'all',seq)
            group(mode,d,'transition',[r for r in seq if r['kind'] in ('density','grouping')])
            for k in ('steady','density','grouping'):
                group(mode,d,k,[r for r in seq if r['kind']==k])
            if not d:
                for esc in (0,1):
                    group(mode,d,'escalation'+str(esc),[r for r in seq if r['escalate']==esc])
    return results


if __name__=='__main__':
    batches=replay()
    write('batches.csv',batches)
    write('summary.csv',summarize(batches))
    pairs=[]
    for mode in ('all','abrupt','gradual'):
        for dwell in (0,2,4,8,16,32,64):
            seq=[r for r in batches if mode in ('all',r['mode']) and dwell in (0,r['dwell'])]
            for ref,arm in [('Host4','GPU4'),('Host128','GPU4'),('Host128','Hybrid')]:
                delta=sorted(r[ref]-r[arm] for r in seq)
                count=len(delta)
                pairs.append(dict(mode=mode,dwell=dwell,reference=ref,arm=arm,batches=count,
                                  wins=sum(x>0 for x in delta),mean_saved_us=round(sum(delta)/count,4),
                                  median_saved_us=round(median(delta),4),
                                  p10_saved_us=round(delta[(count-1)//10],4),p90_saved_us=round(delta[9*(count-1)//10],4)))
    write('paired.csv',pairs)
