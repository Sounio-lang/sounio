"""Check matched marginals, phase resets and disjoint noise counters."""
import argparse
import hashlib
import pathlib
import subprocess
import tempfile
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument('--panel',type=int,default=1,choices=list(range(1,24)))
panel_id=parser.parse_args().panel
blocks = set()
for panel in range(panel_id+1):
    seeds = set()
    for n, lanes in [(250, 256), (4000, 250)]:
        for stress in (0, 1):
            ids = range(7471104+panel*1048576+stress*512+256*(n==250),
                        7471104+panel*1048576+stress*512+256*(n==250)+lanes)
            seeds.update(ids)
            for i in ids:
                for j in range(1+(n==4000)):
                    c = i%32+320*(i//32)+32*j
                    assert c not in blocks
                    blocks.add(c)
    assert len(seeds)==1012
assert len(blocks)==1512*(panel_id+1)
print("noise_blocks",len(blocks))

def mix(z):
    mask=(1<<64)-1
    z=(z*0x9e3779b97f4a7c15)&mask
    z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask
    z=((z^(z>>27))*0x94d049bb133111eb)&mask
    return z^(z>>31)

for n,lanes in [(250,256),(4000,250)]:
    with tempfile.TemporaryDirectory() as tmp:
        panels=[]
        for stress in (0,1):
            path=pathlib.Path(tmp)/str(stress)
            with path.open('wb') as f:
                subprocess.run(['./oracle',str(n),'0',str(stress),str(panel_id),'-1','0','0'],
                               stdout=f,check=True)
            with path.open('rb') as f:
                print(n,stress,hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
            panels.append(np.memmap(path,dtype='<i2',mode='r',shape=(368,n+2,256)))
            phases=np.array([[mix((i<<32)+10+r)%50 for r in range(5)]
                             for i in range(7471104+panel_id*1048576+stress*512+256*(n==250),
                                            7471104+panel_id*1048576+stress*512+256*(n==250)+lanes)])
            print("phase_counts",np.bincount(phases.ravel(),minlength=50).tolist())
            for start in (0,80,144,224,288):
                y=panels[-1][start,2:,:lanes].astype(float)
                print("noisy",n,stress,start,y.mean(),y.var(),np.corrcoef(y[1:].ravel(),y[:-1].ravel())[0,1])
for stride in (1,9):
    for amp in (64,128,256,512,1024):
        y=np.rint(amp*np.sin(np.arange(50)*np.pi/25)).astype(int)
        assert sum(y)==0
        for phase in range(50):
            z=y[(phase+stride*np.arange(50))%50]
            assert sorted(z)==sorted(y)
        print("cycle",stride,amp,sum(z),z@z,np.corrcoef(z,np.roll(z,1))[0,1])
