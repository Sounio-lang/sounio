"""Reconcile Forge phase status and verify the common driver error in each log."""
import csv
import json
from pathlib import Path
import sys

drivers = {
    "native_trust": "native-trust/logs/native_compile_driver.stage1.compile.log",
    **{name: name.replace("_", "-") + "/logs/native_v2_driver_self_compile_gate.log"
       for name in ("science_spine", "semantic_hardening", "f64_ladder", "gum_primitives")}
}
reason = "fn=find_struct_idx_name token=14492 kind=123 reason=unresolved_call text=name_eq"


def check(directory):
    with (directory/"results.tsv").open() as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    statuses = {row["phase"]: row["status"] for row in rows}
    if len(statuses) != len(rows) or len(rows) != 18:
        raise ValueError(directory)
    for key, path in drivers.items():
        if statuses[key] != "fail" or reason not in (directory/path).read_text(errors="replace"):
            raise ValueError(path)
    if "cc was not found" not in (directory/"logs/cpu-bootstrap_fixed_point.log").read_text():
        raise ValueError("bootstrap disposition")
    return statuses


if __name__ == "__main__":
    runs = {p.name: check(p) for p in map(Path, sys.argv[1:])}
    first = next(iter(runs.values()))
    if any(value != first for value in runs.values()):
        raise ValueError(runs)
    print(json.dumps(dict(runs=list(runs), common=first, driver_error=reason), indent=2))
