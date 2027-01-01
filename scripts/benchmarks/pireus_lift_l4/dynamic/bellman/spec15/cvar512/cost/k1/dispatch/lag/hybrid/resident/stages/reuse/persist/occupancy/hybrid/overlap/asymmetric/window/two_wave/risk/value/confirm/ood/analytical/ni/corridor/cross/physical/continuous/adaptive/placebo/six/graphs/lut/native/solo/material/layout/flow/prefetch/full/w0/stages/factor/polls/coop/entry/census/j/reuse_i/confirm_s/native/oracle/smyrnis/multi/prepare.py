import hashlib, csv, json, statistics, subprocess, sys
from pathlib import Path
import numpy as np

s = Path(__file__).resolve().parents[1]
root = Path(sys.argv[1])/'roi_timeseries_s4'
bin = Path(sys.argv[2])
meta = json.loads((root/'roi_extraction_summary.json').read_text())
names = ['insula_bilat','dmn_pcc','dmn_vmpfc','parietal_ips_dlpfc']
rows = {(r['subject'],r['run']):r for r in meta['runs']}
assert len(rows)==52
data = np.empty((26,4,292),'<i8')
counts = []
for i in range(26):
    runs = []
    for run in (1,2):
        r = rows[f'sub-{i+1:02d}',run]
        p = root/r['tsv']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        counts.append([r['roi_voxel_counts'][k] for k in names])
        with p.open() as f:
            reader = csv.DictReader(f,delimiter='\t')
            assert [k for k in reader.fieldnames if not k.startswith('nuis_')]==names
            runs.append([[float(row[k]) for k in names] for row in reader])
    assert np.shape(runs)==(2,146,4) and np.isfinite(runs).all()
    for j,values in enumerate(zip(*sum(runs,[]))):
        mu,sd = statistics.mean(values[:146]),statistics.stdev(values[:146])
        data[i,j] = [round(128*(v-mu)/sd) for v in values]
print('Verified 52 TSVs, 4 ROIs, 146 TRs per run')
for k,n in enumerate(names):
    print(n,np.min(counts,0)[k],np.max(counts,0)[k])
assert np.abs(data).max()<32768
data.tofile('data')
coefs = []
for x in data[:,:,:146].astype(float)/128:
    z = np.column_stack((np.ones(144),x[:,1:-1].T,x[:,:-2].T))
    coefs.append(np.linalg.solve(z.T@z+np.diag([0]+[1]*8),z.T@x[:,2:].T))
np.array(coefs).tofile('var')
warm = np.empty((26,4,21),'<i8')
for j in range(4):
    data[:,j].tofile('bold.raw')
    subprocess.run([sys.executable,s/'residual/prepare.py'],check=True)
    sig = np.fromfile('innov','<i8').reshape(26,292)
    for arm in ['fixed','gated','cal']:
        train = sig.copy()
        if arm=='cal':
            train[:,146:] = 0
        train.tofile('input')
        subprocess.run(['bash','-ec','"$1" <input >ref 3>state 4>prop','_',bin/arm],check=True)
        if arm!='cal':
            Path(f'{arm}{j}').write_bytes(Path('ref').read_bytes())
    warm[:,j,:17] = np.fromfile('state','<i8').reshape(26,17)
    r = sig[:,32:146]
    c = np.fromfile('prop','<i8').reshape(26,114)
    warm[:,j,17] = (c*r).sum(1)
    warm[:,j,18] = (c*c).sum(1)
    a = np.zeros_like(r)
    for t in range(1,114):
        a[:,t]=(7*a[:,t-1]+r[:,t-1]+4)>>3
    warm[:,j,19] = (7*a[:,-1]+r[:,-1]+4)>>3
    warm[:,j,20] = ((a*r).sum(1)/np.maximum(1,(a*a).sum(1))).clip(0,1).view('<i8')
    Path(f'ar{j}').write_bytes(Path('ar.cpu').read_bytes())
warm.tofile('warm')
