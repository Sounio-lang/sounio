"""Compare individual gen2 statuses to the matched HR-C.2 gen1 profiles."""
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "hr-c2"))
from compare import compare, load, require, summary

training = Path(sys.argv[1])
prior = training / "hr-c2-20261221/fixed"
current = training / "hr-c3-20261221/replay"
for root, manifest in [(prior, here.parent/"hr-c2/corrected.sha256"),
                       (current, here/"inputs.sha256")]:
    for row in manifest.read_text().splitlines():
        digest, filename = row.split()
        require(hashlib.sha256((root/filename).read_bytes()).hexdigest() == digest, filename)
report = {}
for label, group, total, left, right in [
    ("data", "data", 86, "47540", "47906"),
    ("default", "lane", 101, "47540", "47906"),
    ("high", "lane", 101, "47541", "47907"),
]:
    before, after = [load(path/job/("corrected-" + group), total)
                     for path, job in [(prior, left), (current, right)]]
    selected = set((current/(group + ".list")).read_text().splitlines())
    require(len(selected) == total and after.keys() <= selected, label)
    report[label] = dict(summary(after, total), changes=compare(before, after),
                         failures=sorted(k for k,v in after.items() if v == "fail"))
print(json.dumps(report, indent=2))
