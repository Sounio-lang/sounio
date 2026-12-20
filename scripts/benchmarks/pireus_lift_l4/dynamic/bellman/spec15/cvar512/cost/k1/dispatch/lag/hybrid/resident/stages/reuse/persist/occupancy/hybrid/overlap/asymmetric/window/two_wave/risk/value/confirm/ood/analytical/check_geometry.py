"""Independent check via clipped cells, measuring distance to the opposite region."""
import numpy as np
from pathlib import Path
from geometry import lookup

def check():
    pts=[(float(x),float(y),float(g)>0) for n,x,y,g in
         (line.split() for line in Path('policy').read_text().splitlines()) if n=='65536']
    pts=list(dict.fromkeys(pts))
    sites=np.array([p[:2] for p in pts])
    routes=np.array([p[2] for p in pts])
    queries=np.array([(e/128,h/4) for h in range(5) for e in range(129)])
    closest=np.argmin(((queries[:,None]-sites)**2).sum(axis=2),axis=1)
    dist=np.full(len(queries),np.inf)
    for site,route in zip(sites,routes):
        poly=list(np.array([[0.,0.],[0.,1.],[1.,1.],[1.,0.]]))
        for other in sites:
            normal=other-site
            middle=(site+other)/2
            new=[]
            for v,w in zip(poly,poly[1:]+poly[:1]):
                a,b=(v-middle)@normal,(w-middle)@normal
                if a<=0: new.append(v)
                if (a>0)!=(b>0):
                    new.append(v+(w-v)*a/(a-b))
            poly=new
        mask=routes[closest]!=route
        for v,w in zip(poly,poly[1:]+poly[:1]):
            d=w-v
            if d@d==0: continue
            t=np.clip((queries[mask]-v)@d/(d@d),0,1)
            err=np.linalg.norm(queries[mask]-v-t[:,None]*d,axis=1)
            dist[mask]=np.minimum(dist[mask],err)
    expected=lookup(Path('policy'))
    assert np.all(np.abs(dist*65536-expected)<=0.5000001)
    assert Path('distance.hpp').read_text().split('{')[1].split('}')[0]==','.join(map(str,expected))
    print('PASS 645 distances checked against opposite cells')
    return expected
if __name__=='__main__':
    check()
