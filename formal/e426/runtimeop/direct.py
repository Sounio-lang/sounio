"""Trace every distinct primary program with a marker in the selector itself."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from plan import emit

assert __debug__
exe = Path(os.environ["SOUC_BIN"]).resolve()
d = Path(sys.argv[1]).resolve()
sha = lambda b: hashlib.sha256(b).hexdigest()
seen = {}
for i, r in enumerate(json.load(open(Path(sys.argv[1]) / "cases.json"))):
    s = emit(r)
    h = sha(s.encode())
    assert h == r["sha"]
    if h in seen:
        assert seen[h] == r["j"]
        continue
    seen[h] = r["j"]
    before, after = s.split("fn identify")
    ids = iter(range(32))
    before = re.sub("return ", lambda _: f'println("ARM{next(ids)}") return ', before)
    s = re.sub(
        r"^(.*fn (?:choose|client|main)\(.*) \{$",
        r"\1 with IO {",
        before + "fn identify" + after,
        flags=re.M,
    )
    (d / "direct.sio").write_text(s)
    elf = d / "direct"
    elf.unlink(missing_ok=True)
    p = subprocess.run(
        [exe, "build", "direct.sio", "-o", "direct"],
        capture_output=True,
        cwd=d,
        timeout=30,
    )
    assert p.returncode == 0 and elf.exists(), (i, p)
    q = subprocess.run([elf], cwd=d, capture_output=True, timeout=30)
    assert (
        q.stdout == f"ARM{r['j']}\n".encode()
        and not q.stderr
        and q.returncode == 40 + r["j"]
    ), (i, q)
    print(
        i,
        r["k"],
        h,
        q.stdout.decode().strip(),
        q.returncode,
        sha(s.encode()),
        sha(elf.read_bytes()),
        sep="\t",
        flush=True,
    )
assert len(seen) == 328
