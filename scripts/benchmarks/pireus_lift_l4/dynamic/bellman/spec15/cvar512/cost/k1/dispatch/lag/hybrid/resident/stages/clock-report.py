"""Independent in-kernel timing of probe, handoff and lookup in microseconds."""
import csv
from pathlib import Path
from statistics import mean,median

with open('batches.csv') as f:
    batches=list(csv.DictReader(f))
lines=Path('clock.log').read_text().splitlines()
assert lines[-1]=='PASS'
result=[]
for line in lines:
    if not line.startswith('clock '): continue
    r=batches[len(result)]
    ramp,d,p,i,e,w,path,*traces=map(int,line.split()[1:])
    assert len(traces)==40
    assert ramp==(r['mode']=='gradual') and path==(r['path']=='D')
    assert [d,p,i,e,w]==[int(r[k]) for k in ('dwell','phase','age','eligible','warps')]
    row={k:r[k] for k in ('mode','dwell','phase','age','path')}
    for flag,name in enumerate(('GPU4','Fused')):
        runs=[traces[j+1:j+4] for j in range(0,40,4) if traces[j]==flag]
        assert len(runs)==5
        example=sorted(runs,key=sum)[2]
        for stage,v in zip(('prefix','handoff','lookup','span'),example+[sum(example)]):
            row[name+'_'+stage]=v/1000
    result.append(row)
assert len(result)==len(batches)==1872
with open('clocks.csv','w') as f:
    out=csv.DictWriter(f,fieldnames=result[0],lineterminator='\n')
    out.writeheader()
    out.writerows(result)
for k in list(result[0])[5:]:
    print(k,round(mean(r[k] for r in result),4),round(median(r[k] for r in result),4))
