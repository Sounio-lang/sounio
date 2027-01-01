"""Regression check for packing a warm GP2 state into ring slot zero."""
import sys
from pathlib import Path
import numpy as np

old,new = map(Path,sys.argv[1:3])
for file,n,fields in [('fresh',81,[16]),('bank',409,[15,95,112,144])]:
    a,b = [np.fromfile(p/file,dtype='<i8').reshape(-1,n) for p in (old,new)]
    expected = 26 if file=='fresh' else 21835+26
    assert a.shape == b.shape == (expected,n)
    mask = np.zeros_like(a,dtype=bool)
    mask[-26:,fields] = True
    assert np.array_equal(a!=b,mask) and np.all(b[mask]-a[mask]==14)
    print(file, "only epoch labels changed",mask.sum())
for file in ('scores','eligibility','size','oracle.log'):
    assert (old/file).read_bytes()==(new/file).read_bytes()
    print(file,"identical")
