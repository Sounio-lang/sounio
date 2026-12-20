"""Clip each opposite-label Voronoi bisector against the full frozen S4 table."""
from math import hypot
from pathlib import Path

def segments(sites):
    # Coordinates are in units of 1/65536. Parameterize the perpendicular
    # bisector by midpoint + t * tangent, clipping to the normalized square.
    for i,(x,y,b) in enumerate(sites):
        for u,v,c in sites[i+1:]:
            if b==c: continue
            mx,my=(x+u)/2,(y+v)/2
            dx,dy=y-v,u-x
            assert dx or dy
            planes=[(1,0,65536),(-1,0,0),(0,1,65536),(0,-1,0)]
            for j,k,_ in sites:
                planes.append((2*(j-x),2*(k-y),j*j+k*k-x*x-y*y))
            lo,hi=-float('inf'),float('inf')
            for aa,bb,cap in planes:
                slope=aa*dx+bb*dy
                intercept=cap-aa*mx-bb*my
                if slope>0: hi=min(hi,intercept/slope)
                elif slope<0: lo=max(lo,intercept/slope)
                elif intercept<0: break
                if lo>hi: break
            else:
                if hi>lo:
                    yield mx,my,dx,dy,lo,hi

def lookup(policy):
    sites=[(round(float(x)*65536),round(float(y)*65536),float(g)>0)
           for n,x,y,g in (line.split() for line in policy.read_text().splitlines()) if n=='65536']
    edges=list(segments(sites))
    assert edges
    def distance(x,y):
        result=[]
        for mx,my,dx,dy,lo,hi in edges:
            t=max(lo,min(hi,((x-mx)*dx+(y-my)*dy)/(dx*dx+dy*dy)))
            result.append(hypot(x-mx-t*dx,y-my-t*dy))
        return round(min(result))
    return [distance(e*512,h*16384) for h in range(5) for e in range(129)]

if __name__=='__main__':
    lut=','.join(map(str,lookup(Path('policy'))))
    Path('distance.hpp').write_text('static const unsigned distanceQ16[]={'+lut+'};\n')
    src=Path(__file__).with_name('Geometric.ptx.in').read_text()
    Path('Geometric.ptx').write_text(src.replace('DISTANCES',lut))
