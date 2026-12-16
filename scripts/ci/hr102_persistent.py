"""HR10.2 compiler contract. Run via hr102_persistent_gate.sh."""
import os
import re
import subprocess
import sys
from pathlib import Path

compiler, tmp = (Path(x).resolve() for x in sys.argv[1:])
routes = ("compile", "--native-v2-compile")
counter = Path("examples/fpga/hr102_counter.sio")
source = tmp / "program.sio"
out = tmp / "output"
cert = tmp / "cert.lean"
standard = "@persistent fn service(s: &![i64; 1]) with Mut, Panic { s[0] = 1 }"
messages = {
    421: "@persistent",
    422: "literal N",
    423: "disjoint indexed storage",
    424: "closed body",
    425: "persistent",
    426: "target or certificate",
    427: "declaration limit",
    38: "cannot borrow exclusively",
}


def invoke(route, path, *flags, code=None, lib=None):
    env = os.environ.copy()
    if lib:
        env["SOUNIO_STDLIB_PATH"] = str(lib)
    result = subprocess.run([compiler, route, path, *flags], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=60)
    log = result.stdout
    if code is None:
        ok = result.returncode == 0 and (route != "check" or "check: OK" in log)
    else:
        lines = [line for line in log.splitlines() if f"error[E{code:03d}]" in line]
        ok = result.returncode == 1 and any(
            messages[code] in line and re.search(r" at (byte )?\d+", line) for line in lines
        )
    if not ok:
        print(path.read_text()[:300], file=sys.stderr)
        raise RuntimeError(f"{route} {path} {flags} expected {code}, got {result.returncode}\n{log[-2000:]}")


def reject(text, code, flags=()):
    source.write_text(text + "\n")
    if not flags:
        invoke("check", source, code=code)
    for route in routes:
        out.unlink(missing_ok=True)
        invoke(route, source, "-o", out, *flags, code=code)
        if out.exists() or cert.exists():
            raise RuntimeError("failed compile produced an artifact")


for route in routes:
    out.unlink(missing_ok=True)
    invoke(route, counter, "-O", "-o", out)
    if subprocess.check_output([out], timeout=10).strip() != b"HR102_COUNTER_PASS":
        raise RuntimeError("counter state lost")

bad = [
    ("@persistent struct T { x: i64 }\nfn good(x: i64) {}", 421),
    ("@persistent " + standard, 421),
    (standard.replace("@persistent", "@persistent(n = 1)"), 421),
    (standard.replace("service", "service<T>"), 421),
    (standard.replace("&!", "&"), 422),
    ("@persistent fn empty() with Mut {}", 422),
    (standard.replace("i64", "i32"), 422),
    (standard.replace("; 1", "; n"), 422),
    (standard.replace("; 1", "; 0"), 422),
    (standard.replace("; 1", "; 17"), 422),
    (standard.replace("s[0]", "s[1]"), 423),
    (standard.replace("s[0] = 1", "for i in 0..2 { s[i as usize] = 1 }"), 423),
    (standard.replace("s[0] = 1", "let alias = s"), 423),
    (standard.replace("with Mut, Panic { s[0] = 1", "-> &![i64; 1] with Mut { s"), 423),
    ("var saved: [i64; 1] = [0; 1]\n" + standard.replace("s[0] = 1", "saved = s"), 423),
    (standard.replace("s[0] = 1", "spawn { s[0] = 1 }"), 424),
    (standard.replace("Mut, ", ""), 424),
    (standard.replace("s[0] = 1", "service(s)"), 424),
    ("fn helper() {}\n" + standard.replace("s[0] = 1", "helper()"), 424),
    ("fn reset(s: &![i64; 1]) with Mut { s[0] = 0 }\n" + standard.replace("s[0] = 1", "invert reset(s)"), 424),
    ("@pipeline(ii = 1) " + standard, 425),
    ("@unroll(2) " + standard, 425),
    ("@clock(mhz = 0) " + standard, 425),
    ("@clock " + standard, 425),
    ("@clock(bad = 1) " + standard, 425),
    ("@clock(mhz = 1) @clock(mhz = 2) " + standard, 425),
    (standard + "\n" + standard.replace("service", "other"), 425),
    (standard.replace("1])", "1], e: i64, out: &![i64; 1])") +
     "\nfn main() with Mut, Panic { var a: [i64; 1] = [0; 1] service(&!a, 0, &!a) }", 38),
]
for text, code in bad:
    reject(text, code)
targets = [
    ("--gpu-target", "dgx-sm121"), ("-t", "wasm"), ("-t", "llvm"), ("--gpu-target", "cuda"),
    ("--emit-lean-cert", cert), ("-t", "fpga-u250", "--emit-lean-cert", cert),
]
for flags in targets:
    reject(standard, 426, flags)

# A failed declaration cannot carry its marker into the next one.
source.write_text("@persistent struct Broken { x: i64 }\n" + standard)
recovery = subprocess.run([compiler, "check", source], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
if recovery.returncode != 1 or recovery.stdout.count(b"error[E421]") != 1 or b"duplicate" in recovery.stdout:
    raise RuntimeError("pending marker leaked on parser recovery")
source.write_text(standard)

# No stale output can turn failure into success, or be overwritten by a fallback.
out.write_bytes(b"sentinel")
for route in routes:
    invoke(route, source, "-t", "fpga-u250", "--emit-lean-cert", cert, "-o", out, code=426)
    if out.read_bytes() != b"sentinel":
        raise RuntimeError("legacy emitter ran after refusal")

source.write_text('// @persistent\nfn persistent_hint() { let text = "@persistent" }\n'
                  + standard.replace("; 1", "; 16"))
invoke("check", source)
source.write_text("@persistent_extra fn ordinary(x: i64) {}")
near = subprocess.run([compiler, "check", source], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
if near.returncode != 1 or b"parse error" not in near.stdout or b"error[E42" in near.stdout:
    raise RuntimeError("prefix mistaken for storage annotation")
prefix = "".join(f"@clock(mhz = 250) fn k{i}() {{}}\n" for i in range(1023))
source.write_text(prefix + standard)
invoke("check", source)
reject(prefix + "@clock(mhz = 250) fn extra() {}\n" + standard, 427)

# Same private name and byte range. Move the marker between the two modules.
lib = tmp / "lib"
lib.mkdir()
source.write_text("use left::alpha\nuse right::bravo\nfn main() {}\n")
left = standard.replace("service", "same")
right = left.replace("&![i64; 1]", "i64".ljust(10)).replace("s[0] = 1", " " * 8)
if len(left) != len(right):
    raise RuntimeError("module collision fixture must have identical offsets")
for marked in (left, right):
    for name, export, body in (("left", "alpha", left), ("right", "bravo", right)):
        if body != marked:
            body = body.replace("@persistent", " " * 11)
        (lib / f"{name}.sio").write_text(body + f"\npub fn {export}() {{}}\n")
    invoke("check", source, code=None if marked == left else 422, lib=lib)
    for route in routes:
        out.unlink(missing_ok=True)
        invoke(route, source, "-t", "fpga-u250", "-o", out, code=426 if marked == left else 422, lib=lib)
        if out.exists():
            raise RuntimeError("imported storage bypassed preflight")

# Link the unmodified kernel to the same trace protocol as HR10.1.
driver = Path("tests/hardware/hr101_trace.sio").read_text()
driver = driver.replace("use hardware::reversible_f32::{f32_step, F32_QUERY}",
                        "const F32_QUERY: i64 = 8589934592").replace("f32_step(", "hr9(")
source.write_text(Path("examples/fpga/hr102_accumulator.sio").read_text() + "\n" + driver)
invoke("compile", source, "-o", tmp / "trace")
print(f"HR102_PERSISTENT_PASS routes=2 negatives={len(bad)+len(targets)+1} modules=2 limit=1024")
