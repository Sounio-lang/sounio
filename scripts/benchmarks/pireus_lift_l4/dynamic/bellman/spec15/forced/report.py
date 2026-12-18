"""Analyze prefix swaps and test a causal scenario retrospectively."""
import csv
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np


def load(arm):
    lines=Path(arm+'.csv').read_text().splitlines()
    y=np.fromstring(lines[0],sep=',',dtype=int)
    data=np.loadtxt(lines[1:],delimiter=',',dtype=int)
    pred=data[:,26:]
    assert np.array_equal(((pred[:-1]-y)**2).sum(axis=1),data[:-1,0])
    assert np.array_equal(data[241,2:42],data[0,2:42])
    return y,data[:,2:26],pred


def energy(x):
    return x@x


def ar(k,x):
    return np.sign(k*x)*((abs(k*x)+8)//16)


def controller(y,base,initial,template=None):
    # Seed-specific pre-window cap from the regenerated Fixed16 history.
    fast=vel=initial
    ema=21013
    predictions=[]
    branches=[]
    for i,(obs,b) in enumerate(zip(y,base,strict=True)):
        predictions.append(b+fast)
        err=obs-b-fast
        limit=min(128,max(4,3*ema//256))
        assert limit==128
        inner=abs(err)<=limit if template is None else template[i]
        branches.append(inner)
        ema=(63*ema+256*min(208,abs(err))+32)//64
        v=(err+8)>>4 if inner else (err+4*vel+4)>>3
        fast+=vel+v
        vel=v
    return np.array(predictions),np.array(branches)


def trajectories():
    y,fs,f=load('Fixed16')
    ys,ss,s=load('Spec')
    yg,gs,g=load('Guard')
    assert np.array_equal(y,ys) and np.array_equal(y,yg)
    assert np.array_equal(gs[0],fs[0]) and np.array_equal(g[0,16:],f[0,16:])
    assert np.array_equal(g[0,:16],s[0,:16])
    assert np.array_equal(fs[235,12:15],ss[0,12:15])
    assert np.array_equal(ss[235,12:15],fs[0,12:15])
    for name,a,p in [('Fixed16',fs,f),('Spec',ss,s),('Guard',gs,g)]:
        print(name,'controller',a[0,12:15],'RMSE',np.sqrt(energy(p[0]-y)/250))
        print('SSE16',(p[0,15]-y[15])**2,'SSE17:250 native, controller swap, off',
              *[energy(p[i,16:]-y[16:]) for i in [0,235,236]])
    excess=np.cumsum((s[0]-y)**2-(f[0]-y)**2)
    print("cumulative 16-19",excess[15:19],"last nonpositive",np.flatnonzero(excess<=0)[-1]+1)
    f,s=f[:,16:],s[:,16:]
    assert np.array_equal(f[234],s[235]) and np.array_equal(s[234],f[235])
    assert np.array_equal(f[236],ar(12,y[15:-1])) and np.array_equal(s[236],ar(13,y[15:-1]))
    base=s[236]-f[236]
    gap=s[0]-f[0]
    print('observed total gap, AR, controller energies and cross term',
          energy(gap),energy(base),energy(gap-base),2*base@(gap-base))
    print('observed gaps 17-18',gap[:2],'excess SSE17:18',
          energy(s[0,:2]-y[16:18])-energy(f[0,:2]-y[16:18]))
    for h in [2,8,16,32,64,128,234]:
        print('excess through',16+h,energy(s[0,:h]-y[16:16+h])-energy(f[0,:h]-y[16:16+h]))
    for p,q,initial in [(f,s,0),(s,f,-142)]:
        ref,b=controller(y[16:],p[236],initial)
        swap,c=controller(y[16:],q[236],initial)
        assert np.array_equal(ref,p[0]) and np.array_equal(swap,p[234])
        locked,_=controller(y[16:],q[236],initial,b)
        assert np.array_equal(locked,p[237])
        print('initial',initial,'branch differences',np.where(b!=c)[0]+17,
              'locked gain',np.linalg.norm(locked-ref)/np.linalg.norm(base),
              'locked peak',abs(locked-ref).max(),'native peak at',abs(swap-ref).argmax()+17)
    with open('response.csv','w') as out:
        table=csv.writer(out,lineterminator='\n')
        table.writerow('start h input_energy controller_energy output_energy gain peak after_energy excess_sse'.split())
        for name,p,drive in [('Fixed16',f,base),('Spec',s,-base)]:
            for h in range(1,235):
                u=drive.copy()
                u[h:]=0
                d=p[h]-p[0]
                row=[name,h,energy(u),energy(d-u),energy(d),np.linalg.norm(d)/np.linalg.norm(u),
                     abs(d).max(),energy(d[h:]),energy(p[h]-y[16:])-energy(p[0]-y[16:])]
                table.writerow(row)
                if h in [1,2,16,64,234]:
                    print(*row)


def cohort():
    data=np.loadtxt(sys.argv[1],delimiter=',',dtype=np.int64)
    d=data[:,-36:].reshape(-1,3,12)
    mask=(d[:,2,7]==1)&(d[:,0,1]==288)
    records=data[mask,:4]
    rows=d[mask]
    assert len(rows)==263
    inputs=''.join(' '.join(map(str,row))+'\n' for row in records)
    pairs=subprocess.check_output(['./cohort'],input=inputs,text=True).splitlines()
    counts=np.zeros((2,3),int)
    with open('audit.csv','w') as out:
        table=csv.writer(out,lineterminator='\n')
        table.writerow('seed k j u v y15 y16 shadow saved energy veto delta_sse'.split())
        for (f,s,g),line in zip(rows,pairs,strict=True):
            k,j,u,v,x,y=map(int,line.split())
            assert [k,j,u,v]==list(f[8:])
            flag=int(subprocess.check_output(['./guard'],input=struct.pack('<7q',k,j,u,v,x,y,f[5])))
            err=y-ar(k,x)
            if j==0:
                assert err*err==s[5]
            saved=f[5]-s[5]
            kick=(err+4)>>3
            next_y=ar(u,y)
            gap=ar(k,y)+kick-next_y
            gap2=ar(k,next_y)+2*kick+((4*kick-gap+4)>>3)-ar(u,next_y)
            valid=j==v==0 and abs(k)<16 and abs(u)<16 and k!=u and abs(err)>128 and abs(gap)>128
            cost=gap**2+gap2**2 if valid else 0
            assert flag==(cost>saved)
            delta=f[3]-saved-s[3]
            counts[flag,int(np.sign(delta))+1]+=1
            table.writerow([f[0],k,j,u,v,x,y,f[5],saved,cost,flag,delta])
            if f[0]==340918943:
                print('focal proxy',gap,gap2,cost,'saved',saved)
                assert flag
    print('keep/veto rows, beneficial/tie/harmful rollback columns',counts)
    print('net veto SSE change',sum(int(r['delta_sse']) for r in csv.DictReader(open('audit.csv')) if r['veto']=='1'))


if __name__=='__main__':
    trajectories()
    cohort()
