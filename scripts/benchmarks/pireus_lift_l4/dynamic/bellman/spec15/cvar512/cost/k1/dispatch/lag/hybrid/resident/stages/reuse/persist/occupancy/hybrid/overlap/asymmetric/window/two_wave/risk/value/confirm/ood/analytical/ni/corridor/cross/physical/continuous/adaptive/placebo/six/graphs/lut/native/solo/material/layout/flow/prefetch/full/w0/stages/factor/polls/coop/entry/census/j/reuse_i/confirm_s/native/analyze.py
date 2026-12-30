"""Validate raw logs against the five frozen panels and retain paired sufficient statistics."""
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import report

def manifest(path):
    return {name:digest for digest,name in (line.split() for line in path.read_text().splitlines())}

def collect(original,device):
    seen=set()
    records=[]
    for c in range(5):
        p=Path(str(c))
        reference=original/p
        for name in ('panel.sha','data.sha','seeds.csv'):
            assert (p/name).read_bytes()==(reference/name).read_bytes()
        job,seeds,rollbacks,rows=report.read_panel(c,seen,device)
        raw=(p/'job.log.gz').read_bytes()
        log=gzip.decompress(raw).decode().splitlines()
        assert log[2].split(',')[0]==device
        if (p/'job.err').exists():
            assert (p/'job.err').stat().st_size==0
        records.append((job,seeds,rollbacks,sha256(raw).hexdigest(),log[2]))
        # All times were integer ns, converted to microseconds by read_panel.
        rows[:,:,1:]*=1000
        assert np.max(abs(rows-np.rint(rows)))<0.01
        np.save(p/'paired.npy',np.rint(rows).astype('<i8'),allow_pickle=False)
    assert len(seen)==67977 and sum(x[2] for x in records)==1151
    assert {k:manifest(Path('frozen.sha'))[k] for k in ('inputs','expected','policy','schedule.txt')} == {
        k:v for k,v in manifest(original/'frozen.sha').items() if k in ('inputs','expected','policy','schedule.txt')}
    report.save('validation',[['panel_id','seeds','rollbacks','log_gz_sha256','device_driver_free'],*records])

def replay():
    jobs=[['panel_id','seeds','rollbacks','arm','wall_Mps','DD_us','DB_us']]
    panels=[]
    with open('validation.csv') as f:
        records=list(csv.DictReader(f))
    assert len(records)==5
    for c,r in enumerate(records):
        data=np.load(str(c)+'/paired.npy',allow_pickle=False)
        assert data.shape==(192,3,17) and data.dtype==np.dtype('<i8')
        rows=data.astype(float)
        rows[:,:,1:]/=1000
        panels.append(rows.reshape(192,-1))
        for arm,v in zip('IS',report.summary(rows.sum(0))[1:3]):
            jobs.append([r['panel_id'],r['seeds'],r['rollbacks'],arm,65536/v[0,0],*v[0,1:]])
    assert np.array_equal(np.vstack(panels).sum(0)[::17],[110080,42505,11144])
    report.summarize(jobs,panels)

if __name__=='__main__':
    if len(sys.argv)==3:
        collect(Path(sys.argv[1]),sys.argv[2])
    elif len(sys.argv)!=1:
        raise SystemExit('Usage: analyze.py [original_receipt "NVIDIA L4"]')
    replay()
