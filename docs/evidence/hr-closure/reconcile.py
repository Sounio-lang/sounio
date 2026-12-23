"""Reproduce the historical path inventory from a full checkout with PR refs."""
from pathlib import Path
import re
import subprocess

main = "15e629194906dca248a25d999ab1962d7e7eaf3a"
here = Path(__file__).resolve().parent

def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()

def tree(ref):
    return dict(line.split("\t", 1)[::-1] for line in
                git("ls-tree", "-r", ref).splitlines())

current = tree(main)
rows = {}
for entry in (here / "heads").read_text().splitlines():
    number, head = entry.split()
    old = tree(head)
    paths = git("diff", "--name-only", main + "..." + head).splitlines()
    for path in paths:
        dest = path
        if path in current:
            result = "identical" if current[path] == old[path] else "evolved"
        elif path.startswith("tests/compile-fail/adr037_"):
            dest = re.sub(r"_e(35[1-5])_", lambda m: "_e%d_" % (int(m[1]) + 4), path)
            if dest not in current:
                raise ValueError(dest)
            result = "renumbered"
        elif path.startswith(("docs/audit/receipts/madaros_adr037_r0_r2_gen2_fixpoint_",
                              "docs/evidence/gen2-fixpoint/5256fd92")):
            result, dest = "historical-evidence", "-"
        else:
            raise ValueError(path)
        rows.setdefault((path, result, dest), []).append(number)
    if number == "3950":
        merged = git("merge-tree", "--write-tree", main, head)
        if merged != git("rev-parse", main + "^{tree}"):
            raise ValueError("Train 11 would change main")

print("path\tstatus_at_4014\tcanonical_path\tPRs")
for key, numbers in sorted(rows.items()):
    print(*key, ",".join(numbers), sep="\t")
