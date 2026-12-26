"""Join the frozen case order to the independently executed checks."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from plan import table, units

if not __debug__:
    raise RuntimeError("Python assertions are required")

directory = Path(sys.argv[1])
mode = sys.argv[2]
cases = json.loads((directory / "cases.json").read_text())
assert Counter(r["group"] for r in cases) == dict(
    matrix=11, arm=146, cube=332, alias=4, distinct=4
)
assert len({r["sha"] for r in cases}) == 328
assert len(units) == 55 and len({u["sha"] for u in units.values()}) == 50
reachable = {(t["unit"], int(t["index"])) for t in table if t["reachable"] == "true"}
assert len(table) == 154 and len(reachable) == 146
assert len({(units[k]["sha"], j) for k, j in reachable}) == 136

if mode == "kernel":
    proofs = (directory / "proofs.txt").read_text().splitlines()
    assert proofs == [f"'trial{i}' depends on axioms: [propext]" for i in range(497)]
    print("E426_KERNEL_OK trials=497")
elif mode == "native":
    observed = set()
    with (directory / "native.tsv").open() as f:
        for i, (r, row) in enumerate(
            zip(cases, csv.DictReader(f, delimiter="\t"), strict=True)
        ):
            assert int(row["id"]) == i and r["k"] == row["unit"]
            assert row["preflight"] == row["build"] == "0"
            j = int(row["exit"]) - 40
            assert j == r["j"]
            if r["group"] == "cube":
                observed.add((r["k"], j))
    assert observed == reachable
    with (directory / "extra.tsv").open() as f:
        extra = list(csv.reader(f, delimiter="\t"))
    assert all(row[2] == row[3] for row in extra)
    assert Counter(row[1] for row in extra) == dict(
        original=115,
        wrong_owner=1,
        wrong_field=1,
        wrong_static=1,
        wrong_alias=1,
        wrong_tag=1,
        unshadow=1,
    )
    print(
        "E426_NATIVE_OK trials=497 probe_sources=328 exits=146/154 original=115 controls=6"
    )
elif mode == "trace":
    markers = {}
    with (directory / "direct.tsv").open() as f:
        for i, k, h, marker, code, src, elf in csv.reader(f, delimiter="\t"):
            assert cases[int(i)]["sha"] == h and h not in markers
            assert marker == f"ARM{int(code) - 40}"
            markers[h] = (units[k]["sha"], int(code) - 40)
    assert len(markers) == 328
    for r in cases:
        assert markers[r["sha"]] == (units[r["k"]]["sha"], r["j"])
    print("E426_TRACE_OK probe_sources=328 panel_ids=55 distinct_inputs=50")
else:
    raise ValueError(mode)
