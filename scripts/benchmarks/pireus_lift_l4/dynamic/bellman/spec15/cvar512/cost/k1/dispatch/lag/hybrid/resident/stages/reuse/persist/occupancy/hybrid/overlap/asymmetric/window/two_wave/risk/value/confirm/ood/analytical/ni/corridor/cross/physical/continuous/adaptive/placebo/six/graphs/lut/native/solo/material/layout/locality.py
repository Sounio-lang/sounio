"""Describe equal-ID runs in the input maps before and after sorting."""
import hashlib,sys
from pathlib import Path
import numpy as np

p=Path(sys.argv[1])
with p.open('rb') as f:
    h=hashlib.file_digest(f,'sha256').hexdigest()
assert h+'  ids' in Path('inputs.sha').read_text().splitlines()
ids=np.memmap(p,mode='r',dtype='<u2',shape=(1937,2048,32))[2:]
print('warps,runs_before,runs_after')
n=before=after=0
for batch in ids:
    n+=len(batch)
    before+=len(batch)+np.count_nonzero(batch[:,1:]!=batch[:,:-1])
    a=np.sort(batch,axis=1)
    after+=len(a)+np.count_nonzero(a[:,1:]!=a[:,:-1])
print(n,before/n,after/n,sep=',')
