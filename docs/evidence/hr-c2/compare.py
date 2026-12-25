"""Compare exported executable results by repository path. Count skips from the suite."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import re
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_case(file):
    return json.loads(file.read_bytes())


def load(path, total):
    if path.is_dir():
        log = path / "logs/cpu-corpus.log"
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(read_case, (path/"test-results").glob("result_*.json")))
    else:
        log = path.with_suffix(".log")
        rows = [json.loads(line) for line in path.with_suffix(".jsonl").read_bytes().splitlines()]
    text = log.read_text(errors="replace")
    require("INCOMPLETE:" not in text and f"Found {total} test files" in text, log)
    stats = dict(re.findall(r"^  (.+?): (\d+)$", text, re.M))
    statuses = {row["relfile"]: row["status"] for row in rows}
    counts = Counter(statuses.values())
    require(len(statuses) == len(rows) == total-int(stats["Skip"]), log)
    require(int(stats["Total"]) == total and int(stats["Fail"]) == counts["fail"], log)
    require(counts["pass"]+counts["vxpas"] == int(stats["Pass"]), log)
    require(counts["xfail"] == int(stats.get("Known failures", 0)), log)
    require(set(counts) <= {"pass","fail","xfail","vxfail","xpas","vxpas"}, counts)
    return statuses


def summary(rows, total):
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return dict(total=total, skipped=total-len(rows), statuses=dict(sorted(Counter(rows.values()).items())),
                path_status_sha256=digest)


def compare(left, right):
    return {p: [left.get(p), right.get(p)] for p in sorted(left.keys() | right.keys())
            if left.get(p) != right.get(p)}


def report(integrated, control, extra, corrected):
    lane = set((extra/"lane.list").read_text().splitlines())
    data = set((extra/"data.list").read_text().splitlines())
    require(len(lane) == 98 and len(data) == 86, "supplement lists")
    low = load(extra/"47371/integrated-lane", 98)
    high = load(extra/"47375/integrated-lane", 98)
    d0 = load(extra/"47371/main-data", 86)
    d1 = load(extra/"47371/integrated-data", 86)
    require(low.keys() == high.keys() <= lane and d0.keys() == d1.keys() <= data, "supplement coverage")
    merged = load(integrated, 4906)
    base = load(control, 4808)
    require(not (lane & base.keys()) and not (data & (merged.keys() | base.keys())), "packet overlap")
    added = {p: merged[p] for p in lane if p in merged}
    common = {p:s for p,s in merged.items() if p not in lane}
    fixed = load(corrected, 4907)
    regression = "tests/run-pass/adr037_declared_swap.sio"
    low2 = load(extra/"fixed/47540/corrected-lane", 101)
    high2 = load(extra/"fixed/47541/corrected-lane", 101)
    d2 = load(extra/"fixed/47540/corrected-data", 86)
    checks = {regression, "tests/run-pass/slice_fat_pointers.sio", "tests/stdlib/quantum/test_linear.sio"}
    require(low2.keys() == high2.keys() == high.keys() | checks, "swap coverage")
    require(d2.keys() == d0.keys(), "data coverage")
    updated = {p:s for p,s in fixed.items() if p not in lane and p != regression}
    require(not data & fixed.keys(), "data overlap")
    return dict(corrected_default=summary(low2, 101), corrected_4GiB=summary(high2, 101),
                corrected_stack_changes=compare(low2, high2),
                focused_delta=compare(high, high2), corrected_data=summary(d2, 86),
                corrected_data_changes=compare(d0, d2),
                corrected=summary(fixed, 4907),
                corrected_changes=compare(base, updated),
                correction_delta=compare(merged, fixed),
                stale_expected_failures=sorted(p for p,v in fixed.items() if v == "xpas"),
                control=summary(base, 4808), integrated=summary(merged, 4906),
                changes=compare(base, common), added=summary(added, 98),
                added_failures=sorted(p for p in added if added[p] != "pass"),
                shared_failures=sorted(p for p in base if base[p] == common.get(p) == "fail"),
                data_control=summary(d0, 86), data_integrated=summary(d1, 86),
                data_changes=compare(d0, d1), lane_default=summary(low, 98),
                lane_4GiB=summary(high, 98), stack_changes=compare(low, high))


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2))
