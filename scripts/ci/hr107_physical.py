"""Audit HR10.7 raw HR9-format replay, benchmark and session evidence."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from statistics import quantiles

from hr107_route import audit, require

CORPUS = "02c48dec90d839c60e84f0639e0963c9f910346d27840ce0cd0067adadddb930"
REPLAY = "3552b7ed95ccd0d958c08f37b1ed075046bf267bdc3ca87fc2196314e0cd595f"
SIZES = (1, 16, 256, 1024, 4096)
QUERY = 2 << 32
ONE = 0x3f800000
STEPS = dict(before=QUERY, remove=(1 << 32) + ONE, query=QUERY, repeat=QUERY,
             restore=ONE, restored=QUERY, reset=3 << 32, empty=QUERY)


def stats(rows):
    return {key: [round(v / 1000, 4) for v in quantiles(
        [r[key] for r in rows], n=4, method="inclusive")]
        for key in ("event", "wall", "submit", "wait", "download")}


def verify(root):
    route = audit(root / "build")
    test = root / "test"
    job = (root / "final-job").read_text().strip()
    log = (test / f"u250-{job}.log").read_text()
    require(job.isdigit() and re.search(rf"^{job}\s+COMPLETED\s+0:0\s+.*gres/fpga:u250=1\b",
                                        (root / "jobs.txt").read_text(), re.M), "allocation")
    for marker in (route["uuid"], route["xclbin_sha256"] + " " + CORPUS,
                   "HR9_REPLAY_PASS fpga 1061170 " + REPLAY, "HR9_BENCH_PASS fpga",
                   "HR107_SESSION_PASS uuid lease reserved absent injected_ack_loss recovery reopen",
                   "HR107_PHYSICAL_PASS"):
        require(marker in log, marker)
    require(len(re.findall(r"DATA_CLK \(Data\)\s+: 250 MHz", log)) == 2, "XRT clock")
    for name, digest in (("cases.jsonl.gz", CORPUS), ("hr9.hw.xclbin", route["xclbin_sha256"]),
                         ("host.jsonl", REPLAY), ("fpga.jsonl", REPLAY)):
        require(hashlib.sha256((test / name).read_bytes()).hexdigest() == digest, name)

    def rows(name):
        with (test / name).open() as stream:
            yield from map(json.loads, stream)

    counts = Counter()
    for tag, words in rows("fpga.jsonl"):
        require(len(words) == 16, "snapshot")
        counts["corpus" if isinstance(tag[0], int) else tag[0]] += 1
    require(counts == {"rtl": 82, "corpus": 3209, "slide-insert": 1024,
                       "slide-remove": 960, "end": 1}, "replay")
    data = []
    seen = set()
    for i, (host, fpga) in enumerate(zip(rows("host-bench.jsonl"),
                                         rows("fpga-bench.jsonl"), strict=True)):
        t = fpga.pop("t")
        require(host.pop("t") is None and host == fpga, f"benchmark mismatch {i}")
        name, n, block = fpga["name"], fpga["n"], fpga["block"]
        require(name == tuple(STEPS)[i % 8] and fpga["cmd"] == STEPS[name], "command")
        require(n in SIZES and block == i // 40, "block or size")
        if i % 8 == 0:
            group = (block, n)
            require(group not in seen, "duplicate case")
            seen.add(group)
        require(group == (block, n), "case changed")
        if STEPS[name] == QUERY:
            require(len(fpga["got"]) == 16 and t["download"] > 0, "query")
        else:
            require(fpga["got"] is None and t["download"] == 0, "update")
        queued, submit, start, end = t["timestamps"]
        require(0 < queued <= submit <= start < end and end-start == t["event"], "event")
        require(t["wall"] >= t["submit"] > 0, "host time")
        t["wait"] = t["wall"] - t["submit"]
        data.append(dict(name=name, n=n, **t))
    require(len(data) == 1640, "benchmark length")
    return dict(replay=counts, words=16 * sum(counts.values()), bench_queries=5 * len(seen),
                units="us Q1 median Q3",
                summary={k: stats([r for r in data if r["name"] == k]) for k in STEPS},
                by_size={n: {k: stats([r for r in data if r["n"] == n and r["name"] == k])
                             for k in ("remove", "query", "repeat")} for n in SIZES},
                bitstream=route["xclbin_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(verify(parser.parse_args().evidence), indent=2))
