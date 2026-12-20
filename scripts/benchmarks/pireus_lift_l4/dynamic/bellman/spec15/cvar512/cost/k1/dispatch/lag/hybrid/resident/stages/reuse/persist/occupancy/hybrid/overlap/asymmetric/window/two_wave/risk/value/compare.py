"""Compare only within a job. Verify both frozen trees against the audited development labels."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def verify(a,b):
    if 'action' not in a:
        assert (a['j'],a['x'])==(b['j'],b['x'])
        return sum(verify(a[k],b[k]) for k in ('left','right'))
    assert a['n']==b['n'] and a['mean_us']==b['mean_us']
    assert a['action']==0
    for i,y in enumerate(b['guarded_us']):
        assert abs(y-(min(b['mean_us'][i],b['mean_us'][i+5])-10))<1e-7
    return a['n']

a,b=[json.loads(Path(p+'model.json').read_text()) for p in ('','slack/')]
assert a['source']==b['source']==hashlib.sha256(Path('development/batches.csv').read_bytes()).hexdigest()
assert verify(a['tree'],b['tree'])==a['n']==b['n']
assert not {r['seed'] for r in load('valuepanel.csv')}.intersection(r['seed'] for r in load('slack/valuepanel.csv'))
records=[]
for prefix in ('','slack/'):
    rows=load(prefix+'batches.csv')
    for group in ('all','ramp','unflagged','flagged','flagged_ramp','BD_flag','BB_flag','W232','W464'):
        def include(r):
            w=int(r['width'])
            if group=='all': return True
            if group=='ramp': return r['kind']=='ramp'
            if group=='unflagged': return not w
            if not w: return False
            return group in ('flagged',f'W{w}',r['transition']+'_flag','flagged_'+r['kind'])
        selected=[r for r in rows if include(r)]
        if not selected: continue
        def saving(c):
            return mean(float(r[c])-float(r['Value']) for r in selected)
        records.append(dict(run=prefix.strip('/') or 'primary',group=group,n=len(selected),
            score_us=mean(int(r['score_ns']) for r in selected)/1000,
            saved_lagged_us=saving('Lagged'),saved_masked_us=saving('Masked'),
            wins_masked=sum(float(r['Masked'])>float(r['Value']) for r in selected)))
with open('effects.csv','w') as f:
    out=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
    out.writeheader()
    out.writerows(records)
