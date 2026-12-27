"""Check the HR-C.2 merge object and compare a Foundry packet with its Git tree."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

FIX = "e8a7bda1855484c9140e6a40a2a5bf722d5ba70a"
MAIN = "ace9aa3014787f48cf45ad19a06ff613ff3eeaac"
LANE = "932d54eded455168c9eace41c572b67d9b1c0583"
MERGE = "ba40e352539c370178715dc1ebf72d21fef5e4ff"
TREE = "70435999e17e6a9f337cf2c934c3f36dd3543812"


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args])


def require(test, message):
    if not test:
        raise ValueError(message)


def files(rev):
    entries = git("ls-tree", "-rz", rev).split(b"\0")
    return {path.decode(): info.split() for entry in entries if entry
            for info, path in [entry.split(b"\t", 1)]}


def merge():
    require(git("show", "-s", "--format=%T %P", MERGE).decode().split() == [TREE, MAIN, LANE], "parents")
    base = git("merge-base", MAIN, LANE).decode().strip()
    old, left, right, actual = map(files, (base, MAIN, LANE, MERGE))
    counts = dict(main=0, lane=0, shared=0)
    overlap = []
    for path in sorted(old.keys() | left.keys() | right.keys() | actual.keys()):
        l, r, o = left.get(path), right.get(path), old.get(path)
        if l != o and r != o:
            overlap.append(path)
            require(actual[path][0] == l[0] == r[0], path)
            with tempfile.TemporaryDirectory() as tmp:
                parts = []
                for idx, obj in enumerate((l, o, r)):
                    p = Path(tmp)/str(idx)
                    p.write_bytes(git("cat-file", "blob", obj[2]))
                    parts.append(p)
                require(git("merge-file", "-p", *parts) == git("show", MERGE+":"+path), path)
            counts["shared"] += 1
        else:
            require(actual.get(path) == (l if r == o else r), path)
            counts["main"] += int(l != o)
            counts["lane"] += int(r != o)
    require(counts == dict(main=406, lane=432, shared=3), counts)
    return dict(commit=MERGE, tree=TREE, parents=[MAIN, LANE], changes=counts, overlap=overlap)


def packet(directory, commit):
    run = json.loads((directory/"run_packet.json").read_text())
    require(run["git"]["commit"] == commit and not run["git"]["dirty"], "snapshot revision")
    src = run["source"]
    archive = Path(src["snapshot_path_local"])
    require(hashlib.sha256(archive.read_bytes()).hexdigest() == src["snapshot_sha256"], "tar hash")
    tracked = files(commit)
    expected = {p for p in tracked if p.startswith(("self-hosted/", "stdlib/", "scripts/ci/", "scripts/lib/"))
                or p in {"bin/souc", "bin/souc-linux-x86_64", "bin/souc-lean-single-x86_64"}}
    if commit in {MERGE, FIX}:
        expected.update(git("diff", "--name-only", MAIN, commit, "--", ":(exclude)docs/evidence/hr-c*").decode().splitlines())
    found = set()
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            path = item.name.removeprefix("./")
            if path not in expected or item.isdir():
                continue
            data = item.linkname.encode() if item.issym() else tar.extractfile(item).read()
            blob = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
            require(tracked[path][2].decode() == blob and path not in found, path)
            found.add(path)
    receipt = json.loads((directory/"madaros-rebuild/rebuild-receipt.json").read_text())
    binary = directory/"madaros-rebuild/madaros"
    sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    require(receipt["status"] == "verified" and sha == receipt["output"]["sha256"], "gen1")
    missing = sorted(expected-found)
    require(len(missing) == 89 and all(x.startswith("stdlib/data/") for x in missing), missing)
    return dict(run=run["run_id"], commit=commit, snapshot=src["snapshot_sha256"],
                checked=len(found), excluded_stdlib_data=len(missing), gen1=sha)


if __name__ == "__main__":
    report = merge()
    for arg in sys.argv[1:]:
        directory = Path(arg)
        commit = json.loads((directory/"run_packet.json").read_text())["git"]["commit"]
        key = {MERGE: "integrated", MAIN: "control", FIX: "corrected"}[commit]
        require(key not in report, key)
        report[key] = packet(directory, commit)
    print(json.dumps(report, indent=2))
