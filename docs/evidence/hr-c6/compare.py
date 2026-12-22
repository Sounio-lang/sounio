"""Compare both Slurm exports using the frozen HR-C.2 suite accounting."""
import json
from pathlib import Path
import runpy
import sys

here = Path(__file__).resolve().parent
old = Path("docs/evidence/hr-c2")
audit = runpy.run_path(str(old/"compare.py"))
load, summary, require = (audit[k] for k in ("load", "summary", "require"))
base, trial, candidate, old_base, old_tested = map(Path, sys.argv[1:])
main = load(base/"corpus", 4895)
before = load(trial/"corpus", 4994)
merged = load(candidate/"corpus", 4994)
focus = load(candidate/"focus", 101)
paths = set((here/"focus.list").read_text().splitlines())
require(len(paths) == 101 and focus.keys() <= paths, "focus scope")
delta = audit["compare"](main, merged)
controls = {"tests/run-pass/slice_fat_pointers.sio", "tests/stdlib/quantum/test_linear.sio"}
added = paths - controls
require(not added.intersection(main), "baseline includes new tests")
shared_delta = {k:v for k,v in delta.items() if k not in added}


def failed(rows):
    return {p for p,s in rows.items() if s == "fail"}


def failures(run):
    rows = [json.loads(line) for line in (run/"corpus.jsonl").read_text().splitlines()]
    return {r["relfile"]: r["output"].split(" |")[0] for r in rows if r["status"] == "fail"}



previous = set(json.loads((old/"comparison.json").read_text())["shared_failures"])
legacy = {}
for mode in ("historical", "lean_single"):
    a, b = [load(folder/mode, 36) for folder in (old_base, old_tested)]
    require(a == b and set(a) == previous, mode)
    legacy[mode] = summary(a, 36)
    legacy[mode]["passes"] = sorted(p for p, status in a.items() if status == "pass")
require(len(legacy["lean_single"]["passes"]) == 36, "lean_single controls")
report = dict(legacy=legacy, before=summary(before, 4994), correction=audit["compare"](before, merged),
              failure_modes=failures(candidate), main=summary(main, 4895), integrated=summary(merged, 4994),
              focused=summary(focus, 101), added=summary({p:merged[p] for p in added & merged.keys()}, 99),
              shared_delta=shared_delta, shared_failures=sorted(failed(main) & failed(merged)),
              added_failures=sorted(failed(merged)-failed(main)),
              baseline_c2_skipped=sorted(previous-main.keys()),
              baseline_c2_executed={p:main[p] for p in sorted(previous & main.keys())},
              baseline_new_since_c2=sorted(failed(main)-previous),
              focused_changes=audit["compare"]({p:merged[p] for p in paths & merged.keys()}, focus))
print(json.dumps(report, indent=2, sort_keys=True))
require(not report["added_failures"] and not failed(focus), "new failures")
require(not shared_delta and failures(base) == failures(candidate), "shared results changed")
require(not report["focused_changes"], "stack-dependent results")
require(report["correction"] == {"tests/gpu/adr037_r3_sol_forensic_dual_ptx.sio":
                                 ["fail", "pass"]}, "unexpected correction delta")
require(all(merged.get(p) == "pass" for p in controls | {"tests/run-pass/call_arg_release_many.sio",
        "tests/run-pass/adr037_declared_swap.sio"}), "dispatch or upstream long-call test")
