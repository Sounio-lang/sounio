"""Compare the HR-C.8 Slurm export with the measured upstream control."""
import json
from pathlib import Path
import runpy
import sys

here = Path(__file__).resolve().parent
audit = runpy.run_path(str(here.parent / "hr-c2/compare.py"))
load, summary, require = (audit[k] for k in ("load", "summary", "require"))
base, candidate = map(Path, sys.argv[1:])
control = load(base / "corpus", 4895)
trial = load(candidate / "corpus", 5003)
focus = load(candidate / "focus", 110)
expected = json.loads((here.parent / "hr-c6/comparison.json").read_text())
require(summary(control, 4895) == expected["main"], "upstream export changed")
require(set(focus) == set((here / "focus.list").read_text().splitlines()), "focused paths")
require(set(focus.values()) == {"pass"}, "focused status")
changed = {p: [status, trial.get(p)] for p, status in control.items() if trial.get(p) != status}
new = {p: status for p, status in trial.items() if p not in control}
failed = sorted(p for p, status in trial.items() if status == "fail")
print(json.dumps(dict(control=summary(control, 4895), candidate=summary(trial, 5003),
                      focus=summary(focus, 110), changed=changed, failures=failed,
                      additional_executed=summary(new, len(new))), indent=2, sort_keys=True))
require(not changed, changed)
require(failed == sorted(expected["shared_failures"]), failed)
require(set(new.values()) == {"pass"} and len(new) == 108, "additional cases")
