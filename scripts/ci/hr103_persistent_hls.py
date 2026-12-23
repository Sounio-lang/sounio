"""Compile standalone Sounio sources. Only test inputs are varied, never generated C++."""
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

compiler, work = (Path(arg).resolve() for arg in sys.argv[1:])
counter = Path("examples/fpga/hr102_counter.sio").read_text()
acc = Path("examples/fpga/hr102_accumulator.sio").read_text()
routes = ("compile", "--native-v2-compile")
cxx = os.getenv("CXX", "g++")
units = {}


def run(*args, env=None):
    p = subprocess.run(args, cwd=work, env=env, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=120)
    if p.returncode:
        raise RuntimeError(f"{args} exited {p.returncode}\n{p.stdout[-2000:]}")
    return p.stdout


def emit(name, text, width, depth, mhz=250):
    src = work / (name + ".sio")
    src.write_text(text)
    file = src.with_suffix(".cpp")
    for i, route in enumerate(routes):
        output = file if not i else work / "alternate.cpp"
        output.unlink(missing_ok=True)
        log = run(compiler, route, src, "-t", "fpga-u250", "-o", output)
        if "SIO_FPGA_PERSISTENT_V1_OK" not in log or output.read_bytes() != file.read_bytes():
            raise RuntimeError(f"missing or divergent persistent emission for {name}\n{log}")
    cpp = file.read_text()
    expected = [
        f"clock_mhz={mhz} ", f'extern "C" void {name}(int64_t event, int64_t *out)',
        f"static int64_t state[{width}] = {{}};", "ARRAY_PARTITION variable=state complete",
        "INTERFACE s_axilite port=event", f"INTERFACE m_axi port=out offset=slave bundle=gmem1 depth={depth}",
        "INTERFACE s_axilite port=return", "sio_step(state, event, out);",
    ]
    if any(cpp.count(t) != 1 for t in expected) or cpp.count("INTERFACE ") != 3 or cpp.count('extern "C"') != 1:
        raise RuntimeError(f"ABI mismatch in {name}\n{cpp[-700:]}")
    if "#pragma" in cpp.split('extern "C"')[0]:
        raise RuntimeError("top pragma on internal function")
    units[file] = hashlib.sha256(file.read_bytes()).hexdigest()
    if width == 1:
        exe = work / name
        run(compiler, "compile", src, "-O", "-o", exe)
        if run(exe).strip() != "HR102_COUNTER_PASS":
            raise RuntimeError("native counter disagreed")
    return cpp.split("static void sio_step(", 1)[1].split('extern "C"')[0]


if any((work / f).exists() for f in ("hr63.cpp", "hr9.cpp", "generate.py")):
    raise RuntimeError("expected isolated fixture directory")
a = "fn helper_a(x: i64) -> i64 { x + 1 }\n"
b = "fn helper_b(x: i64) -> i64 { x + 2 }\n"
original = emit("count", a + b + counter, 1, 1)
variant = counter.replace("count(", "renamed(").replace("@persistent", "@clock(mhz = 175)\n@persistent")
variant = variant.replace("s[0] + step", "s[0]    +    step")
if original != emit("renamed", b + a + variant, 1, 1, 175):
    raise RuntimeError("non-semantic changes altered the core")
mutant = counter.replace("count(", "doubled(").replace("+ step", "+ step * 2").replace("!= 5", "!= 10").replace("!= 7", "!= 14")
if original == emit("doubled", mutant, 1, 1):
    raise RuntimeError("semantic mutation ignored")
emit("hr9", acc, 15, 16)
other = re.sub(r"\bs\b", "cells", acc.replace("hr9(", "audit_stream("))
other = re.sub(r"\bevent\b", "word_in", other)
emit("audit_stream", other, 15, 16)

# Change only a declared dependency. Its fingerprint must change, while
# the closed service body remains the same.
lib = work / "lib"
lib.mkdir()
root = work / "with_import.sio"
root.write_text("use spacing::helper_a\n" + counter)
env = dict(os.environ, SOUNIO_STDLIB_PATH=str(lib))
artifacts = []
for value in (1, 2):
    (lib / "spacing.sio").write_text(a.replace("+ 1", f"+ {value}"))
    path = work / f"dependency{value}.cpp"
    run(compiler, "compile", root, "-t", "fpga-u250", "-o", path, env=env)
    artifacts.append(path.read_text().splitlines())
diff = [line for line, new in zip(*artifacts) if line != new]
if len(diff) != 1 or not diff[0].startswith("// module 1 hash131=") or len(artifacts[0]) != len(artifacts[1]):
    raise RuntimeError("dependency fingerprint missing or unstable")

# Backend errors and a failure in a later declaration cannot publish a
# partial service, or silently hand off to the legacy text emitter.
negative = work / "negative.sio"
for text, diagnostic in [
    (counter.replace("count(", "class("), "E428"),
    (counter.replace("s[0] = 0", "let narrow: i32 = 1 s[0] = narrow"), "E428"),
    (counter.replace("s[0] + step", "if step > 0 { let z = step z } else { 0 }"), "E428"),
    (counter + "\n@persistent fn extra(a: &![i64; 1]) with Mut { a[0] = 1 }", "E425"),
    (counter.replace("s[0] + step", "s[1] + step"), "E423"),
]:
    negative.write_text(text)
    for route in routes:
        target = work / "negative.cpp"
        p = subprocess.run([compiler, route, negative, "-t", "fpga-u250", "-o", target],
                           text=True, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        if p.returncode != 1 or f"error[{diagnostic}]" not in p.stdout or target.exists():
            raise RuntimeError(f"expected {diagnostic} without output on {route}\n{p.stdout}")

# Check that state length, output length and initial zero are independent
# of the counter and reduction shapes.
third = work / "third.sio"
third.write_text("""@persistent
pub fn store(buf: &![i64; 6], cmd: i64, dst: &![i64; 3]) with Mut, Panic {
    let read: bool = cmd == 0
    if read { dst[2] = buf[5] } else { buf[5] = cmd }
}
""")
unit = third.with_suffix(".cpp")
run(compiler, "compile", third, "-t", "fpga-u250", "-o", unit)
if "state[6] = {}" not in unit.read_text() or "depth=3" not in unit.read_text():
    raise RuntimeError("fixed service shape")
units[unit] = hashlib.sha256(unit.read_bytes()).hexdigest()
run(cxx, "-std=c++14", "-O2", "-Wno-unknown-pragmas", *units,
    Path("tests/hardware/hr103_trace.cpp").resolve(), "-o", work / "trace")
for file, digest in units.items():
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise RuntimeError("generated unit changed")
    print(digest, file.name)
print("HR103_HLS_PASS routes=2 tops=6 negative_pairs=5 dependency_mutations=1")
