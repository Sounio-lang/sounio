"""Rebuild the HR-C.0 inventory from frozen Git objects and optional lab copies."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = "4f1ec0ea3a72af477a7791e9a9569c49264f910b"
MAIN = "ace9aa3014787f48cf45ad19a06ff613ff3eeaac"
TRAIN = "4300fd30f5a3310896ff81401d18c7ebfe8e7315"
LANE = "932d54eded455168c9eace41c572b67d9b1c0583"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args]).decode().rstrip("\n")


def changes(start, end):
    return set(git("diff", "--no-renames", "--name-only", start, end).splitlines())


def table(name, header, rows):
    data = "".join("\t".join(row) + "\n" for row in [header.split(), *rows]).encode()
    file = HERE / (name + ".tsv")
    if args.write:
        file.write_bytes(data)
    require(file.read_bytes() == data, f"{name} differs")
    print(name, len(rows))


def inventory():
    for tag, sha in [("main", MAIN), ("train21", TRAIN), ("hr120", LANE)]:
        ref = "refs/tags/hr-c0/" + tag
        require(git("cat-file", "-t", ref) == "tag" and git("rev-parse", ref+"^{}") == sha, ref)
    require(git("merge-base", "--all", MAIN, LANE) == BASE, "merge base")
    require(git("rev-list", "--left-right", "--count", MAIN+"..."+LANE).split() == ["308", "88"], "range")
    git("merge-base", "--is-ancestor", TRAIN, LANE)
    hr108 = "71f7bcf21ee8f78ef787da7c8b7737cc3b5e7dd9"
    git("merge-base", "--is-ancestor", hr108, LANE)
    for path, sha in json.loads(git("show", LANE+":docs/evidence/hr108.json"))["source_sha256"].items():
        blob = subprocess.check_output(["git", "--no-replace-objects", "show", hr108+":"+path])
        require(hashlib.sha256(blob).hexdigest() == sha, path)
    history = []
    for part, start, end in [("train", BASE, TRAIN), ("HR", TRAIN, LANE)]:
        for line in git("log", "--reverse", "--topo-order", "--format=%H%x09%P%x09%s",
                        start+".."+end).splitlines():
            history.append([part, *line.split("\t", 2)])
    require(len(history) == 88, "history")
    table("history", "range commit parents subject", history)
    inherited, hr, main = changes(BASE, TRAIN), changes(TRAIN, LANE), changes(BASE, MAIN)
    paths = changes(BASE, LANE)
    require(paths == inherited | hr, "transient delta")
    files, receipts = [], []
    for line in git("ls-tree", "-r", "--full-tree", LANE, "--", *sorted(paths)).splitlines():
        info, path = line.split("\t")
        mode, kind, oid = info.split()
        require(kind == "blob", path)
        scope = "both" if path in inherited & hr else "HR" if path in hr else "train"
        files.append([scope, "yes" if path in main else "no", mode, oid, path])
        if path.endswith(".receipt"):
            r = dict(s.split("=", 1) for s in git("cat-file", "blob", oid).splitlines() if "=" in s)
            sha = r["gen2_sha256"]
            require(Path(path).stem == r["inputs_key"] and r["rung"] == "fixpoint"
                    and r["gate_rc"] == "0" and sha == r["gen3_sha256"]
                    and re.fullmatch("[a-f0-9]{64}", sha), path)
            git("merge-base", "--is-ancestor", r["commit"], LANE)
            require(r["receipt_doc"] in paths, path)
            receipts.append([scope, r["slurm_job"], r["commit"], sha, path, r["receipt_doc"]])
    require(len(files) == 435 and len(receipts) == 20, "coverage")
    table("paths", "range main_overlap mode blob path", files)
    table("receipts", "range job compiler gen2_gen3_sha256 receipt report", sorted(receipts, key=lambda r: int(r[1])))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lab(root):
    groups = []
    for name in ("reversible", "hr63", "hr7", "hr8", "hr9", "hr10-plan", "hr10.6", "hr10.7", "hr11.8", "hr11.9", "hr12.0"):
        folder = root / name
        manifests = {
            "reversible": ["manifest.sha256", "hr4/manifest.sha256",
                           "hr4/vitis-check.prwTbM/manifest.sha256"],
            "hr63": ["manifest.sha256"],
            "hr11.8": [], "hr11.9": [], "hr12.0": [],
        }
        count = 0
        for relpath in manifests.get(name, ["SHA256SUMS"]):
            manifest = folder / relpath
            for line in manifest.read_text().splitlines():
                sha, rel = line.split(maxsplit=1)
                # Two original absolute paths refer to Train 16 Sounio sources.
                if Path(rel).is_absolute():
                    suffix = rel.split("/train-2026-12-14-t16-adr044/")[-1]
                    require(suffix in ("stdlib/hardware/spatial_reproducible.sio",
                                       "formal/SCSpatialReproducibleFpga.lean"), rel)
                    rev = "ec006d224c3185a5a873889bf5fabc993782a0d5"
                    blob = subprocess.check_output(["git", "--no-replace-objects", "show", rev+":"+suffix])
                    require(hashlib.sha256(blob).hexdigest() == sha, line)
                    count += 1
                    continue
                target = (manifest.parent / rel).resolve()
                require(target.is_relative_to(folder.resolve()) and digest(target) == sha, line)
                count += 1
        files = sorted(p for p in folder.rglob("*") if p.is_file())
        require(files, name)
        h = hashlib.sha256()
        for p in files:
            require(p.resolve().is_relative_to(folder.resolve()), str(p))
            h.update(f"{digest(p)}  {p.relative_to(folder)}\n".encode())
        groups.append([name, str(count), str(len(files)), h.hexdigest()])
    for number, rel in [(118, "hr11.8/results"), (119, "hr11.9/gen2-results")]:
        require(git("show", f"{LANE}:docs/evidence/hr{number}.json") ==
                (root / rel).read_text().rstrip("\n"), rel)
    for rel, sha in json.loads(git("show", LANE+":docs/evidence/hr108.json"))["archive_sha256"].items():
        require(digest(root / rel) == sha, rel)
    # Restore only the pinned auditor and its imports. No compiler or device required.
    raw = root / "hr12.0/raw"
    with tempfile.TemporaryDirectory() as tmp:
        files = ["scripts/ci/hr120", "scripts/ci/hr120_audit.py", "scripts/ci/hr107_route.py",
                 "scripts/ci/hr106_hls.py", "scripts/ci/hr101_replay.py",
                 "benchmarks/gpu/adr044_cross_silicon_reproducible_reduction.py"]
        for path in git("ls-tree", "-r", "--name-only", LANE, "--", *files).splitlines():
            target = Path(tmp) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(subprocess.check_output(["git", "--no-replace-objects", "show", LANE+":"+path]))
        replay = subprocess.check_output([sys.executable, "-B", Path(tmp) / files[1], raw,
                                          raw.parent / "gen2.cpp", "--route", "--board",
                                          raw / "board.bin", "--log", raw / "u250-44815.log"])
        require(json.loads(replay) == json.loads(git("show", LANE+":docs/evidence/hr120.json")),
                "HR12.0 audit")
    table("lab", "directory historical_checks files manifest_sha256", groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path)
    parser.add_argument("--write", action="store_true", help="regenerate reviewed baseline")
    args = parser.parse_args()
    inventory()
    if args.lab:
        lab(args.lab)
    print("HR_C0_PASS")
