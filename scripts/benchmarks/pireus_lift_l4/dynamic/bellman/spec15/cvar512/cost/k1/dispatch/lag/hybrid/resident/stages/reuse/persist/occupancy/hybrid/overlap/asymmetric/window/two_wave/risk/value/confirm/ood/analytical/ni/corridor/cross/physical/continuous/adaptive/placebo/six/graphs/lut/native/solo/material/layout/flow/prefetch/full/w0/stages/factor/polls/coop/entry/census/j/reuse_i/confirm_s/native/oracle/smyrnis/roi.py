"""Verify local ds000102 derivatives and stage unpadded insula pairs."""
import csv, hashlib, json, math, statistics, struct, sys
from pathlib import Path

ds = Path(sys.argv[1])
roi = ds / "roi_timeseries_s4"
prov = json.loads((ds / "PROVENANCE_SHA256.json").read_text())
meta = json.loads((roi / "roi_extraction_summary.json").read_text())
assert prov["n_subjects"] == 26 and meta["n_runs"] == 52
def verify(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
for key in ["dataset_description.json", "participants.tsv"]:
    verify(ds / key, next(f["sha256"] for f in prov["files"] if f["path"] == key))
rows = {(r["subject"], int(r["run"])): r for r in meta["runs"]}
assert len(rows) == 52
def signal(sub, run):
    row = rows[sub, run]
    path = roi / row["tsv"]
    verify(path, row["sha256"])
    with path.open() as f:
        data = [float(r["insula_bilat"]) for r in csv.DictReader(f, delimiter="\t")]
    assert len(data) == 146 and all(map(math.isfinite, data))
    return data
with open("bold.raw", "wb") as f:
    for i in range(1,27):
        a, b = (signal(f"sub-{i:02d}", run) for run in (1,2))
        mu, sd = statistics.mean(a), statistics.stdev(a)
        q = [round(128*(v-mu)/sd) for v in a+b]
        assert max(map(abs,q)) <= 32767
        f.write(struct.pack("<292q", *q))
print("Verified 2 metadata files and 52 ROI TSV files, 26 pairs")
for p in (ds/"PROVENANCE_SHA256.json", roi/"roi_extraction_summary.json", Path("bold.raw")):
    print(hashlib.sha256(p.read_bytes()).hexdigest(), p.name)
