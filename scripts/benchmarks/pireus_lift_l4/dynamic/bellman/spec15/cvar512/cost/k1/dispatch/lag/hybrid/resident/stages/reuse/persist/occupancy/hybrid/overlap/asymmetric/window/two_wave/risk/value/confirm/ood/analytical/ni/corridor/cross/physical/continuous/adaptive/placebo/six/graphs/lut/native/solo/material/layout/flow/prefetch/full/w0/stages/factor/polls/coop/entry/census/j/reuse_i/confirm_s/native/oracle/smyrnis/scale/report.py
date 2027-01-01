"""Summarize resident-device CUDA event samples. One Gupdate is 1e9 channel steps."""
import csv,json
from pathlib import Path
import numpy as np

expected=json.loads(Path('expected.json').read_text())
assert len(expected)==25
for gpu in ('l4','gb10'):
    assert json.loads(Path(gpu,'observed.json').read_text())==expected
    data=np.loadtxt(Path(gpu,'timings.csv'),delimiter=',',skiprows=1)
    assert data.shape==(375,9) and np.isfinite(data).all()
    with open(gpu+'.csv','w') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow('channels layout active_B history_B bare_Gs ready_Gs cp_or_log_us step_us ready_us batch_us single_us ready_p25_us ready_p75_us'.split())
        print(gpu)
        for n in [4,8,16,32,64]:
            for k,name in enumerate('ABCDE'):
                a=data[(data[:,0]==n)&(data[:,1]==k)]
                assert sorted(a[:,2])==list(range(15))
                cp,step,ready,batch,single,bare=np.median(a[:,3:],axis=0)
                assert min(step,ready,batch,single,bare)>0
                cost=cp if k<4 else np.median(a[:,4]-a[:,8])
                size=[24,24,32,16,32][k]
                count=n*4096*8/1000
                vals=[count/bare,count/ready,cost,step,ready,batch,single,*np.percentile(a[:,5],[25,75])]
                writer.writerow([n,name,size,size if k<4 else 64,*[f'{v:.5f}' for v in vals]])
                print(n,name,*['%.2f'%v for v in vals[:7]])
