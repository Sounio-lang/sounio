"""Post hoc accounting for job 44277. Run from the NI receipt directory."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from schedule import make, families

out=Path('disagreements')
out.mkdir(exist_ok=True)
assert hashlib.sha256(Path('ni.log').read_bytes()).hexdigest()=='81528dd78fe3b5b0bc61746864be4f39db156eae40ba63faa53bbf8b89dfc237'
f=pd.read_csv('batches.csv')
data=[]
for line in open('ni.log'):
    x=line.split()
    if x[0]=='sequence':
        seq=int(x[1])
        plan=iter(make(seq%48))
    if x[0]=='risk' and x[-1]=='0':
        if x[1]=='5':
            v=int(x[5])
        else:
            assert x[1]=='2'
            d=int(x[5])
    if x[0]=='batch':
        z=list(map(int,x[1:14]))
        assert tuple(z[:6])==next(plan)
        data.append([seq,*z,v,d,*np.median(np.array(x[14:],float).reshape(4,8),axis=1)])
        v=d=None
cols='sequence span dwell phase age density_bp grouping_bp eligible active path votes hits compact prev Value_width Distance_width Value B Distance D'.split()
logs=pd.DataFrame(data,columns=cols)
assert len(logs)==len(f)==22016
for k in logs:
    if k in f:
        np.testing.assert_allclose(f[k],logs[k],rtol=0,atol=1e-9)
    f[k]=logs[k]
assert (f.family==[list(families)[s%48//8] for s in f.sequence]).all()
assert ((f.span.gt(0)&f.age.le(0))==f.ramp).all() and f.ramp.sum()==4800
assert set(f.Value_width)==set(f.Distance_width)=={0,232}
assert (f.loc[f.prev==1,['Value_width','Distance_width']]==0).all().all()
f['route']=np.where(f.prev,'D','B').astype(object)+np.where(f.path,'D','B').astype(object)
f['action']=np.array(['neither','Value_only','Distance_only','both'])[f.Value_width//232+2*(f.Distance_width//232)]
f['delta']=f.Distance-f.Value
for key in ['votes','hits','density_bp','grouping_bp']:
    f['prior_'+key]=f.groupby('sequence')[key].shift().astype('Int64')
for key,step in [('density',1000),('grouping',2500)]:
    for prefix in ('','prior_'):
        f[prefix+key]=(f[prefix+key+'_bp'].clip(upper=9999)//step)*(step//100)
f['batch_id']=f.index
f[f.action.str.endswith('_only')].to_csv(out/'exclusive.csv',index=False)
rng=np.random.default_rng(44138192)
weights=np.empty((20000,192),dtype=float)
for i in range(6):
    weights[:,np.arange(192)%48//8==i]=rng.multinomial(32,[1/32]*32,size=20000)
results=[]
for scope,frame in [('all',f),('ramp',f[f.ramp==1])]:
    denom=weights@np.bincount(frame.sequence,minlength=192)
    def summarize(group,part):
        sums=np.bincount(part.sequence,weights=part.delta,minlength=192)
        lo,hi=np.quantile((weights@sums)/denom,[.025,.975])
        results.append(dict(scope=scope,group=group,n=len(part),sequences=part.sequence.nunique(),
            BD=(part.route=='BD').sum(),BB=(part.route=='BB').sum(),
            mean_us=part.delta.mean(),contribution_us=sums.sum()/len(frame),lower=lo,upper=hi))
    summarize('total',frame)
    for act,g in frame.groupby('action'):
        summarize(act,g)
    summarize('same',frame[frame.action.isin(['both','neither'])])
    for route,g in frame[frame.action=='Value_only'].groupby('route'):
        summarize('Value_only_'+route,g)
    for family,g in frame[frame.action=='Value_only'].groupby('family'):
        summarize('Value_only_'+family,g)
    only=frame[frame.action=='Value_only']
    same=frame[frame.action.isin(['both','neither'])]
    summarize('same_BD',same[same.route=='BD'])
    summarize('neither_BD',same[(same.action=='neither')&(same.route=='BD')])
    summarize('current_50_70_low',only[only.density.isin([50,60])&(only.grouping==0)])
    summarize('prior_60_80_low',only[only.prior_density.isin([60,70])&(only.prior_grouping==0)])
    summarize('probe_91_97_four',only[only.prior_votes.between(91,97)&(only.prior_hits==4)])
    tables=[]
    for keys in [('family',),('density',),('grouping',),('density','grouping'),
                 ('family','density','grouping'),('prior_density','prior_grouping'),
                 ('prior_votes','prior_hits')]:
        for key,g in frame.groupby(list(keys),dropna=False):
            for act,part in g.groupby('action'):
                bd=part[part.route=='BD']
                bb=part[part.route=='BB']
                tables.append(dict(dimensions='+'.join(keys),**dict(zip(keys,key)),action=act,
                    cell_n=len(g),n=len(part),sequences=part.sequence.nunique(),
                    BD=len(bd),BB=len(bb),mean_us=part.delta.mean(),
                    BD_contribution=bd.delta.sum()/len(frame),BB_contribution=bb.delta.sum()/len(frame),
                    contribution_us=part.delta.sum()/len(frame),within_cell_us=part.delta.sum()/len(g)))
    table=pd.DataFrame(tables)
    np.testing.assert_allclose(table.groupby('dimensions').contribution_us.sum(),frame.delta.mean())
    table.to_csv(out/(scope+'.csv'),index=False,float_format='%.8f')
summary=pd.DataFrame(results)
original=pd.read_csv('summary.csv').set_index('metric')
for scope,metric,sign in [('all','saved_us',-1),('ramp','ramp_excess_us',1)]:
    est=original.loc[metric,['estimate','lower','upper']].to_numpy(float)
    if sign<0: est=-est[[0,2,1]]
    row=summary[(summary.scope==scope)&(summary.group=='total')].iloc[0]
    np.testing.assert_allclose(row[['contribution_us','lower','upper']].to_numpy(float),est)
summary.to_csv(out/'contributions.csv',index=False,float_format='%.8f')
print(summary.round(3).to_string(index=False))
