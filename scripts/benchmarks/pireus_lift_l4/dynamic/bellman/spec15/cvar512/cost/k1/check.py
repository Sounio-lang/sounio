"""Read back the 2x2 receipt and check all medians, queues and rollback counts."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

arms = ("Rank", "Max", "PackedRank", "PackedMax")
raw, results, occupancy = {}, {}, defaultdict(list)
lines = Path("l4.log").read_text().splitlines()
assert lines[-1] == "PASS"
assert "oracle H16K1 C=21835 rollback=357 eligible=486" in lines
for line in lines:
    f = line.split()
    if f[0] in ("raw_us", "timing"):
        dest = raw if f[0] == "raw_us" else results
        key = tuple(f[1:5])
        assert key not in dest
        dest[key] = list(map(float, f[5:]))
    if f[0] == "lifetime":
        occupancy[tuple(f[1:4])].append(list(map(float, f[4:])))
assert len(raw) == len(results) == 48
for n, dense, steps in product(("1","256","65536"), ("0","1"), ("16","250")):
    baseline = median(raw[n,dense,steps,"Rank"])
    for arm in arms:
        key = n,dense,steps,arm
        t = sorted(raw[key])
        assert len(t) == 52 and t[0] > 0
        count,low,mid,high,rate,ns = results[key]
        assert count == (int(n) if dense=="1" else {"1":0,"256":5,"65536":1459}[n])
        assert low == t[5] and high == t[46] and abs(median(t)-mid)<0.00011
        assert abs(int(n)/mid-rate)<0.001 and abs(1000*mid/int(n)-ns)<0.1
        occ = []
        if n == "65536":
            assert f"verified {arm} {steps} unique=21835 rollback=357" in lines
            data = occupancy[dense,steps,arm]
            assert len(data)==5
            occ = [round(median(x),3) for x in zip(*data)]
        print(*key, f"{mid:.3f} us {rate:.4f} M/s {100*(baseline/mid-1):+.2f}%", *occ)
