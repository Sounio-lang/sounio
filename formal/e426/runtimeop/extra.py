"""Additional unchanged-client checks and deliberately wrong probes."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from plan import emit, globals_, parts, units

assert __debug__
d = Path(sys.argv[1]).resolve()
exe = Path(os.environ["SOUC_BIN"]).resolve()
sha = lambda b: hashlib.sha256(b).hexdigest()
rows = json.load(open(Path(sys.argv[1]) / "cases.json"))


def check(i, name, s, want):
    (d / "probe.sio").write_text(s)
    elf = d / "probe"
    elf.unlink(missing_ok=True)

    def run(*args):
        return subprocess.run(args, cwd=d, capture_output=True, timeout=30)

    pre = run(exe, "--check", "probe.sio")
    assert pre.returncode == 0 and b"check: OK" in pre.stdout + pre.stderr, (i, pre)
    run(exe, "build", "probe.sio", "-o", "probe").check_returncode()
    got = run(elf).returncode
    assert got == want, (i, name, got, want)
    print(
        i, name, want, got, sha(s.encode()), sha(elf.read_bytes()), sep="\t", flush=True
    )


for i, r in enumerate(rows):
    k, a = r["k"], r["root"]
    if r["group"] != "arm" or units[k]["escape"]:
        continue
    assert a != 0
    src = parts(k)[0].split("pub fn main")[0]
    main = emit(r).split("pub fn main")[1].split("    return client")[0]
    s = (
        src
        + "pub fn main"
        + main
        + "    let got = client("
        + ", ".join("&x" + str(j) for j in range(len(r["m"])))
        + ")\n"
    )
    if a != -1:
        ptr = globals_[-a - 2] if a < 0 else f"x{a - 1}." + r["field"]
        s += f"    let ptr = &{ptr}\n"
        some = "if (v as i64) == (ptr as i64) { return 47 } return 81"
        none = "return 82"
    else:
        some, none = "return 83", "return 47"
    s += (
        "    match got {\n        Some(v) => { "
        + some
        + " }\n        None => { "
        + none
        + " }\n    }\n    return 111\n}\n"
    )
    check(i, "original", s, 47)


def mutate(name, k, g, j, old, new, want):
    i = next(i for i, r in enumerate(rows) if (r["k"], r["group"], r["j"]) == (k, g, j))
    s = emit(rows[i])
    assert s.count(old) == 1
    check(i, name, s.replace(old, new), want)


mutate("wrong_owner", "c24", "matrix", 1, "ptr = &tmp.value", "ptr = &a1.value", 81)
mutate("wrong_field", "c00", "arm", 0, "ptr = &a1.value", "ptr = &a1.test1", 80)
mutate("wrong_static", "c24", "arm", 0, "ptr = &FALLBACK", "ptr = &a1.value", 80)
mutate("wrong_alias", "c24", "alias", 0, "(a1 as i64) !=", "(a1 as i64) ==", 110)
mutate("wrong_tag", "c24", "matrix", 1, "return 1 }", "return 6 }", 46)
mutate(
    "unshadow",
    "c43",
    "arm",
    0,
    "if p1.flag == 0 { return 0 }",
    "if p1.flag == 1 { return 0 }",
    41,
)
