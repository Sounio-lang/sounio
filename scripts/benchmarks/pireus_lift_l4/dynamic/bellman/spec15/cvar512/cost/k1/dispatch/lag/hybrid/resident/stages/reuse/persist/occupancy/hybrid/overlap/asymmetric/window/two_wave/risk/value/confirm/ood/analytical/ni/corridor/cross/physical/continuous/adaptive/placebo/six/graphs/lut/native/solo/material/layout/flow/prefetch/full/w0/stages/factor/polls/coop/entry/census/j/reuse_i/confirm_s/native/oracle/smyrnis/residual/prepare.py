from pathlib import Path
import numpy as np

# Expanding AR2 calibrated and updated only on prior observations.
data = np.fromfile('bold.raw','<i8').reshape(26,292)
innov = np.zeros_like(data)
forecast = np.empty((26,146))
for i,series in enumerate(data.astype(float)):
    for t in range(32,292):
        x,z,y = series[1:t-1],series[:t-2],series[2:t]
        sx,sz,sy,n = x.sum(),z.sum(),y.sum(),len(y)
        a,b,c = n*(x@x)-sx*sx,n*(x@z)-sx*sz,n*(z@z)-sz*sz
        d,e = n*(x@y)-sx*sy,n*(z@y)-sz*sy
        det = a*c-b*b
        assert det>0
        k,h = (d*c-b*e)/det,(a*e-b*d)/det
        pred = (sy+k*(n*series[t-1]-sx)+h*(n*series[t-2]-sz))/n
        innov[i,t] = round(series[t]-pred)
        if t>=146:
            forecast[i,t-146] = pred
assert np.abs(innov).max()<32768
forecast.tofile('ar.cpu')
innov.tofile('innov')
scalar = np.zeros(26,dtype='<i8')
for r in innov[:,32:146].T:
    scalar = (7*scalar+r+4)>>3
scalar.tofile('scalar.init')
