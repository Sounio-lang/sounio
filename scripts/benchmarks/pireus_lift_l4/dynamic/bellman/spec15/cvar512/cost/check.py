"""Check the resident timing receipt and report device metrics."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

lines = Path("l4.log").read_text().splitlines()
assert lines[-1] == "PASS"
policies = ("Guard", "H16K1", "H16K8")
raw, summary, occupancy = {}, {}, defaultdict(list)
oracle = {}
for line in lines:
    fields = line.split()
    if fields[0] == "oracle":
        oracle[fields[1]] = fields[2:]
    if fields[0] == "lifetime":
        occupancy[tuple(fields[1:4])].append(float(fields[4]))
    if fields[0] in ("raw_us", "timing"):
        table = raw if fields[0] == "raw_us" else summary
        key = tuple(fields[1:5])
        assert key not in table
        table[key] = list(map(float, fields[5:]))
for arm, count in zip(policies, (181,357,277)):
    assert oracle[arm] == ["C=21835", f"rollback={count}", "eligible=486"]
assert len(summary) == len(raw) == 36
for n, dense, steps in product(("1","256","65536"), ("0","1"), ("16","250")):
    base = median(raw[n,dense,steps,"Guard"])
    for arm in policies:
        key = n,dense,steps,arm
        t = sorted(raw[key])
        assert len(t) == 51 and min(t) > 0
        low, mid, high, rate, ns, reset = summary[key]
        assert [t[i] for i in (5,25,45)] == [low,mid,high]
        assert abs(rate - int(n)/mid) < 0.001
        assert abs(ns - 1000*mid/int(n)) < 0.1
        occ = "-"
        if n == "65536":
            samples = occupancy[dense,steps,arm]
            assert len(samples) == 5
            occ = f"{median(samples):.2f}%"
        print(*key, f"{mid:.3f} us {rate:.3f} M/s {ns:.2f} ns {100*(base/mid-1):+.2f}% {occ}")
