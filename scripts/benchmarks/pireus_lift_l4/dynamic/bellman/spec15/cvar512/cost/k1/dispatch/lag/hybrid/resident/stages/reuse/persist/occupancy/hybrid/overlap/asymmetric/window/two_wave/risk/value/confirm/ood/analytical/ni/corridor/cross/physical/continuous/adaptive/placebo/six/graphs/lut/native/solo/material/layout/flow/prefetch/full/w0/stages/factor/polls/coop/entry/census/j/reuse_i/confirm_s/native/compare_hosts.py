"""Paired workload contrasts on one GB10. Keep the two job periods explicit."""
import csv
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import report


def load(root):
    with (root/'validation.csv').open() as f:
        ids=list(csv.DictReader(f))
    rows=[]
    for c,item in enumerate(ids):
        assert item['panel_id'].endswith('-'+str(c))
        panel=np.load(root/str(c)/'paired.npy',allow_pickle=False)
        assert panel.shape==(192,3,17) and panel.dtype==np.dtype('<i8')
        assert np.all(panel[:,0,:]>0)
        rows.append(panel.reshape(192,-1))
    assert len(rows)==5
    return np.vstack(rows)


def main():
    native=load(Path('sounio'))
    control=load(Path('cpp'))
    assert np.array_equal(native[:,::17],control[:,::17])
    for name in ('confirm.sha','ptx.sha'):
        assert (Path('sounio')/name).read_bytes()==(Path('cpp')/name).read_bytes()
    # One joint draw keeps layouts, slots, panels, families and hosts paired.
    paired=report.bootstrap(np.hstack((native,control)))
    values=[]
    for data in np.hsplit(paired,2):
        totals=data.reshape(-1,3,17)
        totals[:,:,1:]/=1000
        values.append(report.summary(totals))
    rows=[['arm','metric','estimate','lo','hi']]
    def emit(arm,name,v):
        lo,hi=np.percentile(v[1:],[2.5,97.5])
        rows.append([arm,name,*np.round([v[0],lo,hi],6)])
    for j,arm in enumerate(('I','S'),1):
        a,b=(val[j] for val in values)
        emit(arm,'native_gain_pct',100*(b[:,0]/a[:,0]-1))
        emit(arm,'native_DD_added_us',a[:,1]-b[:,1])
        emit(arm,'native_DB_added_us',a[:,2]-b[:,2])
    gains=[100*(val[1][:,0]/val[2][:,0]-1) for val in values]
    emit('S_vs_I','native_minus_cpp_gain_pp',gains[0]-gains[1])
    report.save('hosts',rows)


if __name__=='__main__':
    main()
