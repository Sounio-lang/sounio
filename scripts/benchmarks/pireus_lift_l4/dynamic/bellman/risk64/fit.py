"""Fit only Risk. Late15 reuses the frozen age-15 8RB choice."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

parent = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(parent))
from train import features, fit, predict

dev = Path('dev.csv')
assert hashlib.sha256(dev.read_bytes()).hexdigest() == 'c4a737ffaf72d934e2da2439986533d64c9d98e59abbfdeb00ccfe4a0e52e8ff'
rows = np.loadtxt(dev, delimiter=',', dtype=np.int64)
assert set(rows[:, 0]) == {8, 9, 10, 11, *range(24, 52)}
weights = (parent / 'models.json').read_bytes()
assert hashlib.sha256(weights).hexdigest() == '9992628998c729a861985bdb6a8bd2e934c0f08bba1c6a18df2d4f1e226f986c'
base = json.loads(weights)['8RB']
late = {str(t): 256 for t in range(10, 15)}
late['15'] = base['15']

# Penalize large RMSE increases over Fixed16 on the same training stream.
# The penalty remains visible above the ordinary clipped contrast.
rm = np.sqrt(rows[:, 11::6]/250)
fixed = rm[:, -1]
def excess(loss):
    return np.maximum(loss - fixed - 16, 0)

rich = features(rows, True)
future = fixed
risk = {}
for j in reversed(range(6)):
    x = {k: v[:, j] for k, v in rich.items()}
    now = rm[:, j]
    y = np.clip(now - future, -16, 16) + 0.25*(excess(now) - excess(future))
    tree = fit(x, y, rows[:, 7] <= 10+j)
    risk[str(10+j)] = tree
    future = np.where(predict(tree, x) > 0, future, now)
assert risk != base and risk != late
Path('models.json').write_text(json.dumps({'8RB': base, 'Late15': late, 'Risk': risk},
                                         sort_keys=True, indent=1)+'\n')
