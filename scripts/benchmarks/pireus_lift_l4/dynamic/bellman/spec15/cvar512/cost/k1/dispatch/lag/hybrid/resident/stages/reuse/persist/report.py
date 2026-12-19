"""Paired replay accounting, with separate oracles for each implementation."""
import csv
import hashlib
import struct
from pathlib import Path
from statistics import mean, median


def write(name, rows):
    with open(name+'.csv','w') as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        out.writeheader()
        for row in rows:
            out.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})


def seeds():
    cohorts = {}
    for name in ('fresh','holdout'):
        data = Path(name).read_bytes()
        sha = 'fit.sha' if name=='fresh' else 'test.sha'
        assert hashlib.sha256(data).hexdigest()+'  '+name in Path(sha).read_text().splitlines()
        ids = [r[0] for r in struct.iter_unpack('<18q252h',data)]
        assert ids==sorted(set(ids))
        cohorts[name] = ids
    assert not set(cohorts['fresh']).intersection(cohorts['holdout'])
    for i in cohorts['holdout']:
        assert 1810 <= (i-7471104)//1048576 < 1826
    write('seeds',[dict(panel=(i-7471104)//1048576,seed=i) for i in cohorts['holdout']])


if Path('holdout').exists():
    seeds()
arms = ['B','D','Fused','RegB','RegD','Reg']
cut = int(Path('threshold').read_text())
for line in Path('frozen.sha').read_text().splitlines():
    sha, name = line.split()
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
assert Path('test.sha').read_text().startswith(Path('core.sha').read_text())
log = Path('test.log').read_text().splitlines()
assert log[-1]=='PASS' and f'cut {cut}' in log
assert 'fresh 673 eligible=17 rollback=10' in log
checks = []
rows = []
schedule = [(g,d,p,i) for d in (2,4,8,16,32,64) for g in (0,1)
            for p in range(7) for i in range(-3 if g and p else 0,d)]
for line in log:
    f = line.split()
    if f[0]=='rollback':
        n,u,steps,route,count = map(int,f[1:])
        assert steps==250 and count=={21835:357,673:10}[n]
        checks.append((n,u))
    if f[0]!='batch':
        continue
    g,d,p,i,pct,group,e,w,path,votes,hits,compact = map(int,f[1:13])
    assert (g,d,p,i)==schedule[len(rows)] and 0<=compact<=256
    raw = list(map(float,f[13:]))
    assert len(raw)==54 and min(raw)>0
    t = [median(raw[j:j+9]) for j in range(0,54,9)]
    kind = 'steady' if i>0 else 'initial' if not p else 'ramp' if g else 'abrupt'
    rows.append(dict(gradual=g,dwell=d,phase=p,age=i,kind=kind,pct=pct/4,grouped=group/4,
                     eligible=e,warps=w,path=path,votes=votes,hits=hits,compact=compact,
                     **dict(zip(arms,t)), original=min(t[:2]),persistent=min(t[3:5]),
                     fused_selection=t[path]-min(t[:2]),paired_gain=t[2]-t[5]))
assert len(rows)==len(schedule)==1872
assert sorted(checks)==[(n,u) for n in (673,21835) for u in range(6)]
write('batches',rows)
summary = []
for kind in ('all','ramp','abrupt','steady','initial'):
    group = [r for r in rows if kind=='all' or r['kind']==kind]
    def avg(k):
        return mean(r[k] for r in group)
    for a in arms:
        t = avg(a)
        summary.append(dict(kind=kind,arm=a,n=len(group),us=t,Mps=65536/t,
                            gain_pct=100*(avg('Fused')/t-1),
                            vs_original_us=t-avg('original'),vs_persistent_us=t-avg('persistent'),
                            fused_selection_us=avg('fused_selection'),compact_pct=100*avg('compact')/256,
                            wins=sum(r[a]<r['Fused'] for r in group),
                            median_saved_us=median(r['Fused']-r[a] for r in group)))
assert summary[6]['n']==144
write('summary',summary)
print('PASS',len(rows),'paired batches')
