"""Native and Lean checks of minimal recovery records across all 65 widths."""
import os
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from certify_inverse import certify, render

compiler = Path(os.environ["MADAROS_RAW_BIN"]).resolve()
fixture = Path("tests/fixtures/hr115/recovery.sio")
cases = 0


def invoke(text, route="check", error=None, module=None):
    global cases
    with TemporaryDirectory() as tmp:
        src = Path(tmp, "probe.sio")
        src.write_text(text)
        env = os.environ.copy()
        if module:
            Path(tmp, "record_lib.sio").write_text(module)
            env["SOUNIO_STDLIB_PATH"] = tmp
        out = Path(tmp, "prog")
        cmd = [compiler, route, src]
        if route != "check":
            cmd.extend(["-o", out])
        run = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=90)
        log = run.stdout
        if error:
            ok = run.returncode == 1 and f"error[E{error}]" in log and not out.exists()
        else:
            ok = run.returncode == 0 and ("check: OK" in log if route == "check" else out.exists())
        if not ok:
            raise RuntimeError(f"{route} expected {error}, got {run.returncode}\n{text[:500]}\n{log[-1200:]}")
        if out.exists():
            out.chmod(0o700)
            subprocess.run([out], check=True, timeout=15)
        cases += 1


main = "fn main() -> i32 { 0 }\n"
attr = "@information_recoverable(record = save, inverse = undo)"
decl = "fn f(s: i64) -> i64 { wrapping_add(s, s) }\n"
binary = "fn f(s: i64, x: i64) -> i64 { wrapping_add(wrapping_mul(4, s), x) }\n"
caller = """use record_lib::{double, save_double, undo_double}
fn main() -> i32 {
    if double(0) != double(0x8000000000000000) { return 1 }
    if save_double(0) != 0 || save_double(0x8000000000000000) != 1 { return 2 }
    if undo_double(0, 1) != 0x8000000000000000 || undo_double(0, 0) != 0 { return 3 }
    0
}
"""
for route in ("check", "build", "compile", "--native-v2-compile"):
    invoke(fixture.read_text(), route)
    invoke(caller, route, module=fixture.read_text().split("\n\n")[0])
    for invalid, code in (
        (attr + binary, 436),
        (attr.replace("record", "given = s, record") + binary, 429),
        (attr.replace("save", "undo") + decl, 434),
        (attr.replace("save", "f") + decl, 434),
        (attr.replace("record = save, ", "") + decl, 436),
        (attr.replace(", inverse = undo", "") + decl, 436),
        (attr + decl.replace("wrapping_add", "wrapping_mul"), 430),
        (attr + decl.replace("wrapping_add(s, s)", "s + s"), 430),
        (attr + decl.replace("wrapping_add(s, s)", "s ^ s"), 430),
        (attr + decl + "fn wrapping_add(a: i64, b: i64) -> i64 { a }\n", 435),
    ):
        invoke(invalid + main, route, code)
    invoke(attr + decl + "fn main() -> i32 { let v = undo(1) 0 }", route, "010")
    invoke(attr + decl.replace("s, s", "s, 1") +
           "fn main() -> i32 { let v = undo(1, 0) 0 }", route, "010")

# Independent arithmetic oracle. Test the high-bit code as well as the
# decoder with externally supplied output and code, avoiding correlated bugs.
rng = random.Random(115)
mask = (1 << 64) - 1
edges = [0, 1, (1 << 63)-1, 1 << 63, (1 << 63)+1, mask]
declarations = []
samples = 0
for d in range(65):
    a = ((rng.getrandbits(64) | 1) << d) & mask
    b, c = rng.getrandbits(64), rng.getrandbits(64)
    source = f"""@information_recoverable(given = x, record = save{d}, inverse = undo{d})
fn map{d}(s: i64, x: i64) -> i64 {{
    wrapping_sub(wrapping_mul({a:#x}, s), wrapping_add(wrapping_mul(x, {b:#x}), {c:#x}))
}}
"""
    declarations.append(source)
    checks = []
    for s in edges + [rng.getrandbits(64) for _ in range(10)]:
        x = rng.getrandbits(64)
        y = (a*s-b*x-c) & mask
        tag = s >> (64-d)
        args = f"{y:#x}, {x:#x}" + (f", {tag:#x}" if d else "")
        checks.append(f"if map{d}({s:#x}, {x:#x}) != {y:#x} {{ return 1 }}")
        checks.append(f"if save{d}({s:#x}) != {tag:#x} {{ return 2 }}")
        checks.append(f"if undo{d}({args}) != {s:#x} {{ return 3 }}")
        samples += 1
    invoke(source + "fn main() -> i32 {\n" + "\n".join(checks) + "\n0 }", "build")

# A cancelled side coefficient needs no side argument. Retain the top
# two bits for 12*s and exhaust all four colliding states for each low word.
invoke(attr + binary.replace("wrapping_add(wrapping_mul(4, s), x)",
                             "wrapping_add(wrapping_mul(12, s), wrapping_sub(x, x))") + """
fn main() -> i32 with Mut, Panic, Div {
    var i: i64 = 0
    while i < 16384 {
        var j: i64 = 0
        while j < 4 {
            let s = i | (j << 62)
            if f(s, j) != f(i, 0) || save(s) != j || undo(f(i, 0), j) != s { return 1 }
            j = j + 1
        }
        i = i + 1
    }
    0
}
""", "build")
print(f"HR115_NATIVE_PASS cases={cases} widths=65 oracle_pairs={samples} fiber_states=65536", flush=True)

with TemporaryDirectory() as tmp:
    example = Path(tmp, "Example.lean")
    certify(compiler, fixture, example)
    if example.read_bytes() != fixture.with_name("Certificate.lean").read_bytes():
        raise RuntimeError("recovery certificate drift")
    src = Path(tmp, "widths.sio")
    src.write_text("\n".join(declarations) + """
@information_preserving(inverse = untoggle)
fn toggle(s: i64) -> i64 { s ^ 11 }
@information_preserving(inverse = unshift)
fn shift(s: i64) -> i64 { wrapping_add(s, 7) }
""" + main)
    output = Path(tmp, "Widths.lean")
    certify(compiler, src, output)
    proof = output.read_text()
    if proof.count("theorem optimal") != 65 or proof.count("theorem roundtrip") != 2:
        raise RuntimeError("incomplete mixed certificate")
    for d in range(65):
        if f"Optimal input{d} saved{d} output{d} {d} true" not in proof:
            raise RuntimeError(f"wrong reported width for {d}")
    env = dict(os.environ, LEAN_PATH=tmp)
    for name in ("SCInformationContract", "SCInformationInverse", "SCInformationAffine",
                 "SCInformationRecovery"):
        subprocess.run(["lean", "-o", f"{tmp}/{name}.olean", f"{name}.lean"],
                       cwd="formal", env=env, check=True)
    original = example.read_text()
    for before, after in (("output0 1 false", "output0 0 false"),
                          ("(.shr .arg 63)", "(.shr .arg 62)"),
                          ("(.mul .tag", "(.mul .side"),
                          ("(.left 12 .state)", "(.left 6 .state)"),
                          ("def output3 : Tree := .tag", "def output3 : Tree := .arg")):
        if before not in original:
            raise RuntimeError(before)
        example.write_text(original.replace(before, after))
        bad = subprocess.run(["lean", example], cwd="formal", env=env,
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if bad.returncode != 1 or "rfl" not in bad.stdout:
            raise RuntimeError(bad.stdout)
for tree in ("65 s = s = t", "64 s = s", "1 s = > s 64 = t", "0 s = 0 = t",
             "64 s = s = t junk"):
    try:
        render("SIO_RECOVERY_V1 f save g 1 " + tree, "test")
    except ValueError:
        continue
    raise RuntimeError(tree)
print("HR115_PROOF_PASS widths=65 mixed=2 mutations_rejected=5 malformed=5")
