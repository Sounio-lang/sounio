import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from plan import emit

assert __debug__
exe = Path(os.environ["SOUC_BIN"]).resolve()
sha = lambda x: hashlib.sha256(x).hexdigest()
out = Path(sys.argv[1]).resolve()
rows = json.load(open(Path(sys.argv[1]) / "cases.json"))
wr = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
wr.writerow("id unit group expected root preflight build exit elf".split())


def run(cmd):
    return subprocess.run(cmd, cwd=out, timeout=30, capture_output=True)


for i, r in enumerate(rows):
    s = emit(r).encode()
    assert sha(s) == r["sha"]
    (out / "input.sio").write_bytes(s)
    elf = out / "trial"
    elf.unlink(missing_ok=True)
    p = run([exe, "--check", "input.sio"])
    b = e = d = "-"
    if p.returncode == 0 and b"check: OK" in p.stdout + p.stderr:
        q = run([exe, "build", "input.sio", "-o", "trial"])
        b = q.returncode
        if b == 0 and elf.exists():
            data = elf.read_bytes()
            assert data[:4] == b"\x7fELF" and data[18:20] == b"\x3e\0"
            d = sha(data)
            e = run([elf]).returncode
        else:
            (out / f"build{i}").write_bytes(q.stdout + q.stderr)
    else:
        (out / f"check{i}").write_bytes(p.stdout + p.stderr)
    wr.writerow([i, r["k"], r["group"], r["j"], r["root"], p.returncode, b, e, d])
    sys.stdout.flush()
    if e != 40 + r["j"]:
        for phase in ("check", "build"):
            log = out / f"{phase}{i}"
            if log.exists():
                print(log.read_text(errors="replace")[-3000:], file=sys.stderr)
        raise SystemExit(
            f"case {i} {r['k']} expected {40 + r['j']}, got {e} (check={p.returncode}, build={b})"
        )
