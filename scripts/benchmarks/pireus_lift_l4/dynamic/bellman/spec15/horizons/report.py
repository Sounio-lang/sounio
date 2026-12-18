"""Verify counterfactuals, separate predicted from observed losses and audit alerts."""
import csv
import sys
import numpy as np


def load(name):
    data=np.loadtxt(name+'.csv',delimiter=',',dtype=np.int64,ndmin=2)
    return data[:,:250],data[:,250:274],data[:,274:]


def cumulative(y,f,s):
    energy=np.cumsum((s-f)**2,axis=1)
    loss=np.cumsum((s-y)**2-(f-y)**2,axis=1)
    assert np.array_equal(loss,energy+2*np.cumsum((s-f)*(f-y),axis=1))
    return energy,loss


def main():
    y,fs,f=load('realFixed16')
    ys,ss,s=load('realSpec')
    yr,rs,r=load('realRollback')
    assert np.array_equal(y,ys) and np.array_equal(y,yr)
    assert np.array_equal(fs,rs) and np.array_equal(r[:,16:],f[:,16:])
    assert np.array_equal(r[:,:16],s[:,:16])
    saved=int((f[0,15]-y[0,15])**2-(s[0,15]-y[0,15])**2)
    print('saving',saved)
    obs,loss=cumulative(y[:,16:],f[:,16:],s[:,16:])
    print('first energy crossing, first loss crossing, last nonloss (samples)',
          17+np.flatnonzero(obs[0]>saved)[0],17+np.flatnonzero(loss[0]>saved)[0],
          17+np.flatnonzero(loss[0]<=saved)[-1])
    print('RMSE fixed spec rollback',*[np.sqrt(np.mean((p-y)**2)) for p in (f,s,r)])
    z,zf,pf=load('prefixFixed16')
    zs,zt,ps=load('prefixSpec')
    assert np.array_equal(z,zs) and np.all(z[:,:16]==y[:,:16])
    for pred,real,state,prefix in [(pf,f,fs,zf),(ps,s,ss,zt)]:
        assert np.all(pred[:,:16]==real[:,:16]) and np.all(state==prefix)
    assert np.array_equal(z[0,16:32],pf[0,16:32])
    for j in range(16):
        assert np.array_equal(z[j+1,16:32],np.roll(y[0,:16],-j))
    e,d=cumulative(z[:,16:32],pf[:,16:32],ps[:,16:32])
    alerts=np.loadtxt('alerts.csv',delimiter=',',dtype=np.int64)
    for lane,h,b,en,delta,alarm,stress in alerts:
        assert b==saved and en==e[lane,h-1] and delta==d[lane,h-1]
        assert alarm==(en>saved) and stress==(delta>saved)
    cohort=np.loadtxt('cohort.csv',delimiter=',',dtype=np.int64)
    raw=np.loadtxt(sys.argv[1],delimiter=',',dtype=np.int64)
    rows=raw[:,-70:].reshape(-1,5,14)
    kept=rows[(rows[:,0,1]==288)&(rows[:,4,7]==1)]
    with open('horizons.csv','w',newline='') as out,open('tradeoffs.csv','w',newline='') as trade:
        table=csv.writer(out,lineterminator='\n')
        audit=csv.writer(trade,lineterminator='\n')
        table.writerow('h projected_energy projected_fraction observed_energy observed_excess net_excess stress_max_energy stress_max_excess stress_votes'.split())
        audit.writerow('h rule alerts helped false ties net_delta_sse'.split())
        for h in [2,4,8,16]:
            i=h-1
            peak=e[1:,i].max()
            votes=sum(d[1:,i]>saved)
            table.writerow([h,e[0,i],e[0,i]/saved,obs[0,i],loss[0,i],loss[0,i]-saved,peak,d[1:,i].max(),votes])
            seed,_,saving,delta,smooth,worst,total,count=cohort[cohort[:,1]==h].T
            assert np.array_equal(seed,kept[:,0,0])
            assert np.array_equal(saving,kept[:,0,5]-kept[:,1,5])
            assert np.array_equal(delta,kept[:,0,3]-saving-kept[:,1,3])
            j=np.flatnonzero(seed==748815263).item()
            assert (smooth[j],worst[j],total[j],count[j])==(e[0,i],peak,d[1:,i].sum(),votes)
            for name,flag in [('smooth_energy',smooth>saving),('max_energy',worst>saving),
                              ('mean_loss',total>16*saving),('max_loss',count>0)]:
                change=delta[flag]
                audit.writerow([h,name,len(change),sum(change<0),sum(change>0),sum(change==0),change.sum()])


if __name__=='__main__':
    main()
