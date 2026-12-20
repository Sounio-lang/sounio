"""One fixed challenge schedule. Coordinates in basis points."""
families={
    'density': [(9400,0),(1800,0),(8100,0),(3800,0),(9700,0),(1200,0)],
    'grouping': [(4200,0),(4200,10000),(4200,2000),(4200,9500),(4200,3500),(4200,8800)],
    'sparse': [(20,0),(600,0),(40,0),(280,0),(10,0),(800,0)],
    'reversal': [(9500,1000),(1500,9000),(6000,4500),(2400,7100),(8800,2200),(5400,5000)],
    'boundary': [(6400,0),(7200,0),(6550,0),(7050,0),(6600,0),(7100,0)],
    'abrupt': [(9800,300),(900,9300),(8200,6000),(3000,0),(6400,9700),(1200,1400)]}
def make(seq):
    family,points=list(families.items())[seq//8]
    j=seq%8
    durations=[1,3,7,12,24,48,96,256]
    for phase,(e,g) in enumerate(points):
        dwell=durations[j] if phase==1+j%5 else (3,6,9,12)[(phase+j)%4]
        span=0 if phase==0 or family=='abrupt' or phase==1+j%5 else 2**(1+((j+phase-1-int(phase>1+j%5))%4))
        for age in range(1-span if span else 0,dwell):
            def at(start,stop):
                return stop if age>=0 else (start*(-age)+stop*(span+age)+span//2)//span
            yield span,dwell,phase,age,at(points[phase-1][0],e),at(points[phase-1][1],g)
if __name__=='__main__':
    for seq in range(48):
        for row in make(seq):
            print(seq,*row)
