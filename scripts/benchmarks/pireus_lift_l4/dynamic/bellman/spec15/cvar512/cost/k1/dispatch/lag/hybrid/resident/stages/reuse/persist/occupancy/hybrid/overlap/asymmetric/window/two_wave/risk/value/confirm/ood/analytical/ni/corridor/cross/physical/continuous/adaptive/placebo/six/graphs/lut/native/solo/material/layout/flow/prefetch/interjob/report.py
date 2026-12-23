"""Run from the interjob receipt directory. No Python optimization."""
import csv
import gzip
from collections import Counter
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Assertions required")


def lines(name):
    with gzip.open(name + ".gz", "rt") as stream:
        return stream.read().splitlines()


def save(name, rows):
    with open(name + ".csv", "w") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)


def manifest(name):
    return {filename: digest for digest, filename in
            map(str.split, Path(name + ".sha").read_text().splitlines())}


jobs = Path("jobs").read_text().split()
assert len(jobs) == len(set(jobs)) == 5
account = [line.split('|') for line in Path('accounting.txt').read_text().splitlines()]
assert sorted(r[0] for r in account) == sorted(jobs)
assert all(r[1] == 'COMPLETED' and r[3] == '0:0' for r in account)
ref = [tuple(map(int, line.split()[1:])) for line in lines("../../../../../oracle.log")
       if line.startswith("selected ")]
assert len(ref) == 1935 and sum(v[2] for v in ref) == 507
counts = Counter(s for s, tick, route in ref)
n = np.array([counts[i] for i in range(192)])
assert len(counts) == 134 and n.sum() == 1935
assert manifest('../flow')['Flow0.cubin'] == manifest('../../flow')['Flow6.cubin']
assert manifest('../inputs') == manifest('../../inputs')
for k, v in manifest('../flow').items():
    if k == "run" or k.startswith("Indirect"):
        assert manifest('../../flow')[k] == v

sensors = [["job", "samples"] + [f"{k}_{p}" for k in ("MHz", "watts", "C")
                                 for p in ("min", "median", "max", "mean")]]
med = np.zeros((5, 192, 2))
for j, job in enumerate(jobs):
    log = lines(job + ".log")
    assert log[0] == "JOB=" + job and log[-1] == "PASS" and "NVIDIA L4" in log[2]
    assert [l for l in log if l.startswith("verified ")] == [f"verified {i}" for i in range(5)]
    assert [l for l in log if l.startswith("resources ")] == [f"resources {i} 8 128" for i in range(8)]
    for key in ("inputs", "flow"):
        assert all(log.count(k + ": OK") == 1 for k in manifest("../" + key))
    obs = np.zeros((192, 16, 8, 2))
    order = Counter()
    for line in log:
        if line.startswith("time "):
            s, k, r, arm, gpu, wall = map(int, line.split()[1:])
            assert 0 <= s < 192 and 0 <= r < 16 and 0 <= arm < 8
            assert k == counts[s] and min(gpu, wall) > 0 and not obs[s, r, arm, 0]
            assert arm == ([0,1,7,2,6,3,5,4][order[s,r]] + r + s) % 8
            order[s,r] += 1
            obs[s,r,arm] = gpu, wall
    assert np.all(obs[n > 0] > 0) and np.count_nonzero(obs[:,:,:,0]) == 17152
    med[j] = np.median(obs[:,:,0,:], axis=1) / 1000
    readings = list(csv.reader(lines(job + ".sensors")))
    assert "clocks.current.sm" in readings[0][1] and "power.draw" in readings[0][2]
    x = np.array([[float(q.split()[0]) for q in row[1:4]] for row in readings[1:]])
    assert x.shape[0] > 100 and x.shape[1] == 3 and np.isfinite(x).all()
    sensors.append([job, len(x), *np.round(np.column_stack(
        (x.min(0), np.median(x,0), x.max(0), x.mean(0))).ravel(), 3)])
save("telemetry", sensors)

rng = np.random.default_rng(51466)
B = 50000
jw = rng.multinomial(5, [0.2]*5, size=B)
sw = np.empty((B,192), dtype=np.int16)
for family in range(6):
    sw[:,np.arange(192)%48//8 == family] = rng.multinomial(32, [1/32]*32, size=B)
assert np.all(sw @ n > 0)
times = med.sum(1) / n.sum()
rows = [["job", "gpu_us", "wall_us", "gpu_Mps", "wall_Mps"]]
for job, t in zip(jobs, times):
    rows.append([job, *np.round(t, 6), *np.round(65536/t, 6)])
save("rates", rows)

intervals = [["metric","resampling","estimate","lo","hi"]]
for axis, name in enumerate(("gpu", "wall")):
    job_means = (sw @ med[:,:,axis].T) / (sw @ n)[:,None]
    models = {"joint": (jw * job_means).sum(1)/5,
              "jobs": jw @ times[:,axis]/5,
              "sequences": job_means.mean(1)}
    for model, sample in models.items():
        for unit, transform in (("us", lambda v:v), ("Mps", lambda v:65536/v)):
            lo, hi = np.percentile(transform(sample), [2.5,97.5])
            intervals.append([name+"_"+unit, model, *np.round(
                [transform(times[:,axis].mean()), lo, hi], 6)])
            if name == "wall" and model == "joint" and unit == "Mps":
                print("Lower endpoint > 70:", bool(lo > 70))
save("intervals", intervals)
print("PASS", len(jobs), len(ref), len(counts), B)
