"""Check the two-parent candidate and attribute every path in the source delta."""
import csv
from pathlib import Path
import subprocess
import tempfile

MAIN = "8f23004cee92bd3dd65cb88473dd85d6fc0f97df"
LANE = "47b9681aed973584815caf1e9bf102479d64e8e3"
CANDIDATE = "4ec1ea868710b15dab8b18ea81f29020799858b6"


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args])


def changed(a, b):
    return set(git("diff", "--no-renames", "--name-only", a, b).decode().splitlines())


def require(ok, why):
    if not ok:
        raise ValueError(why)


def tree(rev):
    rows = git("ls-tree", "-rz", rev).split(b"\0")
    return {path.decode(): meta.decode().split() for row in rows if row
            for meta, path in [row.split(b"\t", 1)]}


require(git("show", "-s", "--format=%P", CANDIDATE).decode().split() == [MAIN, LANE], "parents")
base = git("merge-base", MAIN, LANE).decode().strip()
require(base == "ace9aa3014787f48cf45ad19a06ff613ff3eeaac", "merge base")
ours, theirs = changed(base, MAIN), changed(base, LANE)
both = ours & theirs
require(both == {".github/workflows/ci.yml", "self-hosted/check/check.sio"}, both)
require(changed(MAIN, CANDIDATE) == theirs and changed(LANE, CANDIDATE) == ours, "scope")
main, lane, result = map(tree, (MAIN, LANE, CANDIDATE))
with tempfile.TemporaryDirectory() as tmp:
    for path in both:
        files = []
        for rev in (MAIN, base, LANE):
            f = Path(tmp)/rev
            f.write_bytes(git("show", rev+":"+path))
            files.append(f)
        require(git("merge-file", "-p", *files) == git("show", CANDIDATE+":"+path), path)
        require(main[path][:2] == result[path][:2] == lane[path][:2], path)
UPSTREAM = "07a9bedc4898ebb6fc426536206ba74401b98296"
TESTED = "8dd83c049ba82e5ab65ad73443c1dba9607c3d5c"
fix = {"scripts/dev/run_sio_test_suite_v2.sh",
       "tests/gpu/adr037_r3_sol_forensic_dual_ptx.sio.madaros-stack-kib"}
extra = changed(MAIN, UPSTREAM)
require(all(p.startswith(("docs/", "tests/sc_generic/")) for p in extra), "upstream scope")
require(not extra.intersection(theirs | fix), "upstream overlap")
require(changed(CANDIDATE, TESTED) == extra | fix, "post-merge changes")
require(changed(UPSTREAM, TESTED) == theirs | fix, "review scope")
result = tree(TESTED)
require(all(result[p] == entry for p, entry in tree(UPSTREAM).items() if p in extra),
        "upstream content")
with open("docs/evidence/hr-c0/paths.tsv") as f:
    groups = {r["path"]:r["range"] for r in csv.DictReader(f, delimiter="\t")}
print("range\tupstream_overlap\tmode\tblob\tpath")
for path in sorted(theirs | fix):
    mode, kind, blob = result[path]
    print(groups.get(path, "harness" if path in fix else "consolidation"), "yes" if path in both else "no", mode, blob, path, sep="\t")
