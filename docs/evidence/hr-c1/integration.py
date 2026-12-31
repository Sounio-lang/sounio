"""Contrast the frozen full merge with transplanting the net post-Train delta."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def key(tree):
    lines = []
    for line in git("show", tree+":scripts/ci/gen2_receipt_inputs.txt").splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        if not line.startswith("param "):
            line += " " + git("rev-parse", "--verify", tree+":"+line)
        lines.append(line+"\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


main, train, lane = ("hr-c0/"+v for v in ("main", "train21", "hr120"))
full = git("merge-tree", "--write-tree", main, lane)
partial = subprocess.run(["git", "merge-tree", "--write-tree", "--name-only",
                          "--merge-base="+train, main, lane], capture_output=True, text=True)
if partial.returncode != 1:
    raise ValueError(partial)
paths = partial.stdout.partition("\n\n")[0].splitlines()[1:]
if len(paths) != 11:
    raise ValueError(paths)
keys = {t: key(t) for t in [main, lane, full]}
for tree, sha in keys.items():
    entry = git("ls-tree", tree, "docs/evidence/gen2-fixpoint/"+sha+".receipt")
    if bool(entry) != (tree != full):
        raise ValueError((tree, entry))
modules = ["SCCore", "SCRev"]
with tempfile.TemporaryDirectory() as tmp:
    for file in ["lean-toolchain", *(m+".lean" for m in modules)]:
        Path(tmp, file).write_bytes(subprocess.check_output(["git", "show", full+":formal/"+file]))
    for m in modules:
        subprocess.run(["lean", "-o", m+".olean", m+".lean"], cwd=tmp, env={
            **os.environ, "LEAN_PATH": tmp}, check=True, stdout=subprocess.DEVNULL)
print(json.dumps(dict(merge_tree=full, partial_conflicts=paths, input_keys=keys,
                      merged_receipt=False, compiled_lean=modules,
                      changed_compiler_files=git("diff", "--name-only", lane, full,
                                                 "--", "self-hosted").splitlines()), indent=2))
