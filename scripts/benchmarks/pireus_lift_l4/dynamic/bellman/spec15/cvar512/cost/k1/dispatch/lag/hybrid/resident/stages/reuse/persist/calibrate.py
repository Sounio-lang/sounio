"""Choose the minimum mean paired batch median on the development run only."""
from pathlib import Path
from statistics import mean, median
import hashlib

lines = Path('fit.log').read_text().splitlines()
assert lines[-1] == 'PASS' and 'cut -1' in lines
rows = [list(map(float,s.split()[13:])) for s in lines if s.startswith('batch ')]
assert len(rows) == 250 and all(len(r)==45 and min(r)>0 for r in rows)
scores = [mean(median(r[i:i+5]) for r in rows) for i in range(0,45,5)]
cut = scores.index(min(scores))
Path('calibration.csv').write_text('min_saved_warps,mean_us\n'+''.join(
    f'{k},{v:.6f}\n' for k,v in enumerate(scores)))
Path('threshold').write_text(f'{cut}\n')
with open('frozen.sha','w') as f:
    for name in ['fit.log','fit.sha','core.sha','threshold','calibration.csv']:
        print(hashlib.sha256(Path(name).read_bytes()).hexdigest(), name, sep='  ', file=f)
print('frozen',cut,scores)
