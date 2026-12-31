"""Replay measured HR-C.5 jobs against the frozen lab and independent oracles."""
from pathlib import Path
import csv
import hashlib
import json
import re
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DIRS = dict(hr7="hr7", hr8="hr8/routed", hr9="hr9",
            hr107="hr10.7/test", hr120="hr12.0/raw")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def frame_trace(path):
    n = 16385
    guard = 0xdeadbeef55aabbcc
    mask = (1 << 64) - 1
    rejected = (guard,) * n + (1, guard)
    rows = struct.iter_unpack(f"<{n+2}Q", path.read_bytes())
    for p, x in enumerate((0, mask)):
        src = tuple(((256*p + i//64 % 256) << 55) | ((1 << 55)-1 if i % 2 else 0)
                    for i in range(n))
        y = tuple((1536*a + 512*x + 7) & mask for a in src)
        for j, expected in enumerate((y + (0, guard), rejected, rejected,
                                      src + (0, guard), rejected)):
            check(next(rows, None) == expected, ("witness", p, j))
    check(next(rows, None) is None, "trailing commands")


def replay(lab, root, jobs):
    with tempfile.TemporaryDirectory() as tmp:
        overlay = Path(tmp)
        for rel in ("hr7/host.jsonl", "hr8/l4.jsonl", "hr8/rtx4000ada.jsonl",
                    "hr10.6/hr9_tb.cpp", "hr9/host.jsonl", "hr10.7/test/host.jsonl",
                    "hr7/cases.jsonl.gz", "hr8/cases.jsonl.gz", "hr9/cases.jsonl.gz"):
            (overlay/rel).parent.mkdir(parents=True, exist_ok=True)
            (overlay/rel).symlink_to(lab/rel)
        for stage in ("hr7", "hr8", "hr9", "hr107"):
            rel = Path(DIRS[stage])/"fpga.jsonl"
            path = root/jobs[stage]/rel.name
            (overlay/rel).parent.mkdir(parents=True, exist_ok=True)
            (overlay/rel).symlink_to(path)
            with path.open() as new, (lab/rel).open() as old:
                for a, b in zip(new, old, strict=True):
                    if stage in ("hr7", "hr8"):
                        a, b = json.loads(a), json.loads(b)
                        del a["host_task_ms"], b["host_task_ms"]
                    check(a == b, stage)
        subprocess.run([sys.executable, "-B", HERE.parent/"hr-c1/f32.py", overlay],
                       check=True, stdout=sys.stderr)


def verify(lab, root, emitted):
    jobs = dict(line.split() for line in (root/"jobs").read_text().splitlines())
    check(jobs.keys() == DIRS.keys() | {"witness"} and len(set(jobs.values())) == 6, "jobs")
    pins = {k: pin for k, _, pin in (s.split() for s in (HERE/"images.tsv").read_text().splitlines())}
    with (root/"slurm.psv").open() as f:
        accounting = {row["JobID"]: row for row in csv.DictReader(f, delimiter="|")}
    out = {}
    for stage, job in jobs.items():
        record = accounting[job]
        check(record["State"] == "COMPLETED" and record["ExitCode"] == "0:0"
              and record["NodeList"] == "dl380-dl380-proxmox"
              and "gres/fpga:u250=1" in record["AllocTRES"].split(","), job)
        key = "hr120" if stage == "witness" else stage
        old = lab/DIRS[key]
        run = root/job
        manifest = run/"device.sha256"
        check(digest(manifest) == digest(old/manifest.name) == pins[key], stage)
        log = root/f"u250-{job}.log"
        lines = log.read_text().splitlines()
        for row in manifest.read_text().splitlines():
            sha, name = row.split()
            check(digest(run/name) == sha and lines.count(name+": OK") == 2, name)
        image, = run.glob("*.hw.xclbin")
        check(digest(image) == digest(old/image.name), image)
        uuid = (run/"uuid").read_text().strip() if (run/"uuid").exists() else "-"
        identity = f"{job} dl380-dl380-proxmox 0000:d8:00.1 /dev/dri/renderD128 {uuid}"
        mhz = 137 if stage == "hr7" else 250
        check(identity in lines and re.findall(r"DATA_CLK \(Data\)\s+: (\d+) MHz",
                                               log.read_text()) == [str(mhz)], job)
        name, marker = {"hr120": ("board.bin", "HR120_JOB_PASS"),
                        "witness": ("witness.bin", "HR_C5_WITNESS_PASS")}.get(
                            stage, ("fpga.jsonl", stage+"_JOB_PASS"))
        trace = digest(run/name)
        check(lines[-2].split() == [trace, name] and lines[-1] == marker, job)
        out[stage] = dict(job=int(job), data_mhz=mhz, image=digest(image),
                          trace=trace, log=digest(log))
        if stage == "hr107":
            check("HR107_SESSION_PASS uuid lease reserved absent injected_ack_loss recovery reopen"
                  in lines, "session")
        if stage == "witness":
            check("HR120_FRAME_WITNESS_PASS offsets=64 tags=512" in lines, "tags")
            frame_trace(run/name)
            lib, = [s.split()[0] for s in lines if s.endswith("  /opt/xilinx/xrt/lib/libxrt_coreutil.so.2")]
            check(lib == digest(root/"libxrt_copy.so"), "XRT library")
            out[stage]["xrt"] = lib
            for name in ("hr120_frame_witness.cpp", "hr120_xrt_witness.cpp"):
                out[stage][name] = digest(REPO/"tests/hardware"/name)
            names = set()
            for line in (run/"objects.sha256").read_text().splitlines():
                sha, obj = line.split()
                names.add(obj)
                check(digest(run/obj) == sha and obj+": OK" in lines, obj)
                out[stage][obj] = sha
            check(names == {"adapter.o", "witness.o", "witness"}, "host artifacts")
    replay(lab, root, jobs)
    for src, paths in {"hr63_reversible_batch": ["hr7/hr63.cpp", "hr8/hr63.cpp"],
                       "hr102_accumulator": ["hr10.7/build/hr9.cpp"],
                       "hr120_recover": ["hr12.0/raw/recover_frame.cpp"]}.items():
        for rel in paths:
            check(digest(emitted/(src+".cpp")) == digest(lab/rel), rel)
        out[src] = digest(emitted/(src+".cpp"))
    job = jobs["hr120"]
    audit = json.loads(subprocess.check_output([
        sys.executable, "-B", REPO/"scripts/ci/hr120_audit.py", lab/DIRS["hr120"],
        emitted/"hr120_recover.cpp", "--route", "--board", root/job/"board.bin",
        "--log", root/f"u250-{job}.log"]))
    archived = json.loads((HERE.parent/"hr120.json").read_text())
    for field in ("job", "log_sha256"):
        del archived["board"][field], audit["board"][field]
    check(audit == archived, "HR12 route and trace")
    return out


if __name__ == "__main__":
    print(json.dumps(verify(*(Path(x).resolve() for x in sys.argv[1:])), indent=2, sort_keys=True))
