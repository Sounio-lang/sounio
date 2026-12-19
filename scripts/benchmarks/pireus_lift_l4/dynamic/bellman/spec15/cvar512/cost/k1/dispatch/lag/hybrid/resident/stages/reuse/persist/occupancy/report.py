"""Audit occupancy and timings against the persistent register reference."""
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

parent = Path(sys.argv[1]) if len(sys.argv)>1 else Path('..')
blocks = (64,128,256)
caps = (96,128,160,192,224)
names = ['Fused']+[f'T{t}_16_{c}' for t in blocks for c in caps]
stages = ['Fused','GateMax16','GateSelect16','GateGatherMax16']


def save(path, rows):
    with open(path,'w') as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:round(x,6) if isinstance(x,float) else x for k,x in row.items()})


def read_log(path):
    lines = Path(path).read_text().splitlines()
    assert lines[-1]=='PASS' and 'device 58 1536' in lines
    assert 'fresh 673 eligible=17 rollback=10' in lines
    return [x.split() for x in lines]


def assembly(*files):
    data = {}
    for file in files:
        for line in Path(file).read_text().splitlines():
            if line.startswith(('T','Gate','Fused')):
                name = line
            if 'bytes spill stores' in line:
                data[name] = tuple(map(int,re.findall(r'(\d+) bytes',line)))
    return data


def resources(log,compiled):
    rows = {}
    for f in log:
        if f[0]!='resources' or f[1] not in compiled:
            continue
        name = f[1]
        threads,regs,shared,local,ctas = map(int,f[2:])
        stack,stores,loads = compiled[name]
        assert stack==local
        cap = int(name.split('_')[-1]) if name.startswith('T') else 0
        if cap:
            assert regs<=cap and shared==threads*104+4
        rows[name] = dict(kernel=name,threads=threads,cap=cap,registers=regs,
                          shared_B=shared,local_B=local,spill_store_B=stores,spill_load_B=loads,
                          blocks_per_sm=ctas,warps_per_sm=ctas*threads//32,
                          potential_pct=100*ctas*threads/1536)
    assert set(rows)==set(compiled)
    return rows


def check_batches(log):
    prior = (parent/'test.log').read_text().splitlines()
    assert prior[0]=='JOB=43310' and prior[-1]=='PASS'
    old = [s.split() for s in prior if s.startswith('batch ')]
    hashes = set(Path('occupancy.sha').read_text().splitlines())
    for line in (parent/'test.sha').read_text().splitlines():
        if line.split()[1] in ('inputs','expected','holdout','policy') or line.split()[1][:-6] in stages:
            assert line in hashes
    audits = Counter()
    rows = []
    for f in log:
        if f[0]=='rollback':
            force,n,u,steps,packed,count = map(int,f[1:])
            assert steps==250 and count=={21835:357,673:10}[n]
            if force:
                assert u and packed==65536//blocks[(u-1)//5]
            audits[force,n,u]+=1
        if f[0]!='batch':
            continue
        prev = old[len(rows)]
        assert prev[1:12]==f[1:12] and prev[12]==f[14]
        g,d,p,i,pct,group,e,w,path,votes,hits,*packed = map(int,f[1:15])
        raw = list(map(float,f[15:]))
        assert len(raw)==144 and min(raw)>0
        times = [median(raw[k:k+9]) for k in range(0,len(raw),9)]
        kind = 'steady' if i>0 else 'initial' if not p else 'ramp' if g else 'abrupt'
        rows.append(dict(gradual=g,dwell=d,phase=p,age=i,kind=kind,pct=pct/4,grouped=group/4,
                         eligible=e,warps=w,path=path,votes=votes,hits=hits,
                         **{f'D{t}':v for t,v in zip(blocks,packed)},**dict(zip(names,times))))
    assert len(rows)==len(old)==1872
    assert audits==Counter((f,n,u) for f in (0,1) for n in (21835,673) for u in range(f,16))
    return rows


def clocks(timed,rows):
    path = Path('timers') if Path('timers/clocks.log').exists() else Path('.')
    alt = read_log(path/'clocks.log')
    info = resources(alt,assembly(path/'clocks-assembly.txt'))
    save('clock-resources.csv',list(info.values()))
    for name,resource in info.items():
        assert timed[name]['blocks_per_sm']==resource['blocks_per_sm']
    expected = {(r['gradual'],r['dwell'],r['phase'],r['age']):r for r in rows if r['dwell']<=8}
    seen = set()
    samples = defaultdict(list)
    for f in alt:
        if f[0]!='clock':
            continue
        g,d,p,i,u,packed,*data = map(int,f[1:])
        key = g,d,p,i
        assert key in expected and (key,u) not in seen
        seen.add((key,u))
        assert packed==(0 if u else expected[key]['path']) and len(data)==(2 if u else 8)
        if not u:
            for k,name in enumerate(stages):
                samples['stage_'+name].append(data[2*k:2*k+2])
        samples[names[u]].append((sum(data[::2]),sum(data[1::2])))
    assert len(seen)==len(expected)*16==4000
    output = []
    for name,pairs in samples.items():
        assert len(pairs)==250
        work = sum(x for x,_ in pairs)
        span = sum(y for _,y in pairs)
        output.append(dict(kernel=name,intervals=len(pairs),warp_ns=work,span_ns=span,
                           timed_warp_pct=100*work/(span*58*48)))
    save('warp-times.csv',output)
    return {r['kernel']:r['timed_warp_pct'] for r in output}


log = read_log('occupancy.log')
res = resources(log,assembly('baseline-assembly.txt','sweep-assembly.txt'))
save('resources.csv',list(res.values()))
rows = check_batches(log)
save('batches.csv',rows)
estimate = clocks(res,rows)
summary = []
for kind in ('all','ramp','abrupt','steady','initial','fused_B','fused_D'):
    sub = [r for r in rows if kind=='all' or r['kind']==kind]
    if kind.startswith('fused_'):
        sub = [r for r in rows if r['path']==int(kind=='fused_D')]
    baseline = mean(r['Fused'] for r in sub)
    for name in names:
        t = mean(r[name] for r in sub)
        delta = [r[name]-r['Fused'] for r in sub]
        threads = res[name]['threads']
        reg = name!='Fused'
        summary.append(dict(kind=kind,arm=name,n=len(sub),mean_us=t,Mps=65536/t,
                            gain_pct=100*(baseline/t-1),extra_us=t-baseline,
                            median_extra_us=median(delta),wins=sum(x<0 for x in delta),
                            cut=6*threads//256 if reg else '',
                            packed_pct=100*mean(r[f'D{threads}']*threads/65536 for r in sub) if reg else '',
                            potential_pct=res[name]['potential_pct'] if reg else '',
                            clock_subset_pct=estimate[name] if kind=='all' else ''))
assert summary[16]['n']==144
save('summary.csv',summary)
print('PASS',len(rows),'batches, 62 rollback controls, 4000 clock traces')
