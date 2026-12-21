"""Fit only on the two historical panels, emit integer CPU and PTX trees."""
import csv
from pathlib import Path
import numpy as np
import sys

def features(v,h,age,pv,ph):
    return [v,h,age,v-pv,h-ph]

def train(q):
    rows=[]
    for parent in (q,q/'corridor'):
        last={}
        with (parent/'batches.csv').open() as f:
            for r in csv.DictReader(f):
                s=int(r['sequence'])
                b,v,h,age,pv,ph=last.get(s,(-1,0,0,0,0,0))
                path=int(r['path'])
                if b==0 and r['Value_width']=='232' and r['Distance_width']=='0':
                    rows.append(features(v,h,age,pv,ph)+[path])
                last[s]=(path,int(r['votes']),int(r['hits']),age+1 if path==b else 1,v,h)
    assert len(rows)==3963 and sum(r[-1] for r in rows)==1024
    return np.array(rows)

def split(a,depth=0):
    # Minimize binary squared error with 80 observations per terminal node.
    n=len(a)
    k=int(a[:,-1].sum())
    best=(k*k/n, None)
    if depth<4:
        for j in range(5):
            for val in np.unique(a[:,j]):
                mask=a[:,j]<=val
                m=int(mask.sum())
                if min(m,n-m)<80:
                    continue
                z=int(a[mask,-1].sum())
                gain=z*z/m+(k-z)**2/(n-m)
                if gain>best[0]+1e-10:
                    best=(gain,(j,int(val),mask))
    if best[1] is None:
        return (k+1,n+2)
    j,val,mask=best[1]
    return (j,val,split(a[mask],depth+1),split(a[~mask],depth+1))

def predict(tree,x):
    while len(tree)==4:
        j,val,l,r=tree
        tree=l if x[j]<=val else r
    return (tree[0]*1000000+tree[1]//2)//tree[1]

def emit(tree,tag='root'):
    if len(tree)==2:
        p=predict(tree,[])
        return f'return {p};',f'mov.u32 %r,{p}; bra done;'
    j,val,l,r=tree
    a,b=emit(l,tag+'L')
    c,d=emit(r,tag+'R')
    return (f'if(x[{j}]<={val}){{{a}}}else{{{c}}}',
            f'setp.gt.s32 %p,%x{j},{val}; @%p bra {tag};\n{b}\n{tag}:\n{d}')

if __name__=='__main__':
    tree=split(train(Path(sys.argv[1])))
    print(tree)
    cpp,ptx=emit(tree)
    Path('tree.hpp').write_text('unsigned forecast(const int *x){'+cpp+'}\n')
    Path('Adaptive.ptx').write_text(""".version 7.8
.target sm_89
.address_size 64
.visible .entry dyn(.param .u64 prior,.param .u64 result){
.reg .b64 %a,%b;
.reg .b32 %x<5>,%r;
.reg .pred %p;
ld.param.u64 %a,[prior];
ld.param.u64 %b,[result];
ld.global.u32 %x0,[%a+12];
ld.global.u32 %x1,[%a+16];
ld.global.u32 %x2,[%a+20];
sub.u64 %a,%a,144;
ld.global.u32 %x3,[%a+12];
ld.global.u32 %x4,[%a+16];
sub.s32 %x3,%x0,%x3;
sub.s32 %x4,%x1,%x4;
"""+ptx+"\ndone:\nst.global.u32 [%b],%r; ret;\n}\n")
