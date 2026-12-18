"""Independent checks of the planted three-vertex fixture, including both clip tests."""
import csv
import math
import statistics
import struct
import sys
from pathlib import Path

with Path(sys.argv[1]).open() as f:
    rows = {(int(row['subject']), row['region'], row['quantity']): row['value']
            for row in csv.DictReader(f, delimiter='\t')}
complete = len(sys.argv) > 2 and sys.argv[2] == 'complete'
assert len(rows) == 5*(200*39+45+7)

def check(region, key, expected):
    for subject in range(1, 6):
        actual = float(rows[subject, region, key])
        assert abs(expected-actual) <= 1e-9, (subject, region, key, actual, expected)

def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]

def signal(t, run):
    return math.sin(2*math.pi*(t%150)/150*run) + 0.2*math.cos(2*math.pi*t/15)

def center(a):
    m = statistics.mean(a)
    return [x-m for x in a]

def profile(a):
    means = [statistics.mean(a[t::15]) for t in range(15)]
    return [x-means[t%15] for t,x in enumerate(a)]

def predict(run, shift=0):
    return list(map(statistics.mean, zip(*[
        center([f32(signal(t+15+150*r+shift,run)) for t in range(135)])
        for r in range(4)])))

def empirical(run, lag):
    y = center([f32(signal(.709+1.5*i-5, run)) for i in range(410)])
    slope = sum((i-204.5)*v for i,v in enumerate(y))/sum((i-204.5)**2 for i in range(410))
    y = center([v-(i-204.5)*slope for i,v in enumerate(y)])
    sd = statistics.stdev(y)
    reps = []
    for r in range(4):
        times = [(t+15+5+lag+150*r-.709)/1.5 for t in range(135)]
        reps.append(center([(y[int(i)]*(1-i%1)+y[int(i)+1]*(i%1))/sd for i in times]))
    return reps

def series(lag):
    groups = [empirical(run,lag) for run in range(1,7)]
    return [sum((g[r] for g in groups),[]) for r in range(4)]

def avg(reps):
    return list(map(statistics.mean,zip(*reps)))

x = sum((predict(run) for run in range(1,7)),[])
reps = series(0)
y = avg(reps)
corr = statistics.correlation
check('AUD','r',corr(x,y))
check('AUD','r_spec',corr(profile(x),profile(y)))
between = sum(t*t for t in center(y))
within = sum(sum(t*t for t in center(rep)) for rep in reps)
nc = math.sqrt((4*between-within/4)/(3*between))
check('AUD','nc',nc)
check('AUD','ratio',corr(x,y)/nc)
for lag in range(-10,11):
    check('AUD',f'lag.{lag}',corr(x,avg(series(lag))))
for c,ctrl in enumerate([x[135:]+x[:135]]+[sum((predict(run,s) for run in range(1,7)),[]) for s in [19,37]],1):
    check('AUD',f'C{c}.r',corr(ctrl,y))
    check('AUD',f'C{c}.r_spec',corr(profile(ctrl),profile(y)))
kernel = [math.exp(-t)*(t**5/120-t**15/(6*math.factorial(15))) for t in range(33)]
loud = []
for run in range(1,7):
    series_in = [2+signal(t,run) for t in range(615)]
    convolved = [sum(kernel[k]*series_in[t-k] for k in range(min(t,32)+1)) for t in range(615)]
    loud.extend(avg([center(convolved[15+r*150:150+r*150]) for r in range(4)]))
zero_offset = avg(series(-5))
check('AUD','C4.r',corr(loud,zero_offset))
check('AUD','C4.r_spec',corr(profile(loud),profile(zero_offset)))
for run in range(1,7):
    check('AUD',f'n_constant.{run}',2)

mask = 2**64-1
def below(seed,k,n):
    z = (seed+(k+1)*0x9e3779b97f4a7c15)&mask
    z = ((z^(z>>30))*0xbf58476d1ce4e5b9)&mask
    z = ((z^(z>>27))*0x94d049bb133111eb)&mask
    return ((z^(z>>31))>>33)%n

def intervals(x,y,specific):
    suff = '_spec' if specific else ''
    prefix = 'spec_' if specific else ''
    x,y = center(x),center(y)
    xc,yc = [x[i:i+15] for i in range(0,810,15)], [y[i:i+15] for i in range(0,810,15)]
    dot = lambda a,b: sum(t*u for t,u in zip(a,b))
    moments = [(sum(a),sum(b),dot(a,a),dot(b,b),dot(a,b)) for a,b in zip(xc,yc)]
    norm = math.sqrt(dot(x,x)*dot(y,y))
    cross = [[dot(a,b)/norm for b in yc] for a in xc]
    obs = corr(x,y)
    samples = []
    hits = 1
    null = []
    for b in range(5000):
        draw = [below(20261218,b*54+c,54) for c in range(54)]
        ax,ay,xx,yy,xy = map(sum,zip(*(moments[i] for i in draw)))
        samples.append((xy-ax*ay/810)/math.sqrt((xx-ax**2/810)*(yy-ay**2/810)))
        order = list(range(54))
        for c in range(53,0,-1):
            j = below(20261219,b*54+c,c+1)
            order[c],order[j] = order[j],order[c]
        shuffled = sum(cross[j][c] for c,j in enumerate(order))
        null.append(shuffled)
        hits += shuffled >= obs-1e-12
    samples.sort()
    for p,key in [(0.025,'ci_lo'),(0.975,'ci_hi')]:
        k = p*4999
        check('AUD',prefix+key,samples[int(k)]*(1-k%1)+samples[int(k)+1]*(k%1))
    check('AUD','p'+suff,hits/5001)
    return null

null = intervals(x,y,False)
intervals(profile(x),profile(y),True)
if complete:
    corrected = sum(v>=corr(x,y)-1e-12 for v in null)
    for p in range(1,201):
        check(f'P{p:03d}','p_max',(corrected+1)/5001)
        check(f'P{p:03d}','q_bh',(corrected+1)/5001)
else:
    alternate = sum((predict(run,13) for run in range(1,7)),[])
    target = corr(alternate,y)
    a, b = center(alternate), center(y)
    norm = math.sqrt(sum(v*v for v in a)*sum(v*v for v in b))
    cross = [[sum(a[15*c+t]*b[15*d+t] for t in range(15))/norm for d in range(54)] for c in range(54)]
    null_alt = []
    for i in range(5000):
        order = list(range(54))
        for c in range(53,0,-1):
            j = below(20261219,i*54+c,c+1)
            order[c],order[j] = order[j],order[c]
        null_alt.append(sum(cross[j][c] for c,j in enumerate(order)))
    maximum = list(map(max,null,null_alt))
    p1 = (1+sum(v>=corr(x,y)-1e-12 for v in null))/5001
    p2 = (1+sum(v>=target-1e-12 for v in null_alt))/5001
    assert p1 < p2
    for parcel,r,pr,q in [('P001',corr(x,y),p1,min(p1*100,p2*50)),('P002',target,p2,p2*50),
                          ('P101',corr(x,y),p1,min(p1*100,p2*50)),('P102',target,p2,p2*50)]:
        check(parcel,'r',r)
        check(parcel,'p',pr)
        check(parcel,'q_bh',min(1,q))
        check(parcel,'p_max',(1+sum(v>=r-1e-12 for v in maximum))/5001)
if complete:
    for net in ['Vis','SomMot','DorsAttn','SalVentAttn','Limbic','Cont','Default']:
        check(net,'r',corr(x,y))
    for p in range(1,201):
        check(f'P{p:03d}','r',corr(x,y))
print('fixture oracle passed')
