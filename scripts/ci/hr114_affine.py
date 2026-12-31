"""Exercise compiled word arithmetic, independently replay witnesses and audit proofs."""
import os
import random
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from certify_inverse import certify, render

compiler = Path(os.environ["MADAROS_RAW_BIN"]).resolve()
fixture = Path("tests/fixtures/hr114/affine.sio")
routes = ("check", "build", "compile", "--native-v2-compile")
witness = re.compile(r"collision \(state,side\)=\(0,(-?\d+)\) and \((-?\d+),(-?\d+)\) -> (-?\d+)")
mod = 1 << 64
top = 1 << 63
cases = collisions = 0


def invoke(text, route="check", error=None, coeff=None, module=None):
    global cases, collisions
    with TemporaryDirectory() as tmp:
        src = Path(tmp, "probe.sio")
        src.write_text(text)
        env = os.environ.copy()
        if module:
            Path(tmp, "affine_lib.sio").write_text(module)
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
        if coeff:
            a, b, c = coeff
            match = witness.search(log)
            if not match:
                raise RuntimeError(log)
            x, t, y, result = map(int, match.groups())
            if not (all(-top <= v < top for v in (x, t, y, result)) and t and
                    (x == y) == (error == 431) and
                    (b*x+c) % mod == (a*t+b*y+c) % mod == result % mod):
                raise RuntimeError(log)
            collisions += 1
        if out.exists():
            out.chmod(0o700)
            subprocess.run([out], check=True, timeout=15)
        cases += 1


keep = "@information_preserving"
given = keep + "(given = x, inverse = undo)"
loss = "@information_erasing"
main = "fn main() -> i32 { 0 }\n"
fake = "pub fn wrapping_mul(a: i64, b: i64) -> i64 { 0 }\n"


def program(attr, expr):
    return f"{attr}\nfn f(s: i64, x: i64) -> i64 {{ {expr} }}\n" + main


for route in routes:
    invoke(fixture.read_text(), route)
    invoke("use affine_lib::{encode, decode}\nfn main() -> i32 { if decode(encode(3, 9), 9) != 3 { return 1 } 0 }",
           route, module=fixture.read_text().split("@information_preserving(inverse")[0])
    invoke(program(given, "wrapping_mul(2, s)"), route, 431, (2, 0, 0))
    invoke(program(keep, "wrapping_sub(x, s)"), route, 433, (-1, 1, 0))
    invoke(program(loss, "wrapping_sub(x, s)"), route, 432)
    invoke(program(given, "wrapping_mul(s, x)"), route, 430)
    invoke(program(given, "s + x"), route, 430)
    invoke(program(given, "wrapping_add(s, x)") + fake, route, 435)
    invoke("use affine_lib::wrapping_mul\n" + program(given, "wrapping_mul(3, s)"),
           route, 435, module=fake)

for body in ("wrapping_mul(s, s)", "wrapping_add(s ^ x, x)", "wrapping_sub(s, x + 1)",
             "wrapping_add(s, x, 1)", "wrapping_add(s)", "wrapping_add(s, y)",
             "wrapping_mul(wrapping_add(1, 2), s)", "s * 3", "s - x", "s / x"):
    invoke(program(given, body), error=430)
invoke(program(keep, "wrapping_add(s, 7)").replace("x: i64", "wrapping_mul: i64"), error=435)
invoke(fake + main)  # No affine contract, so existing shadowing rules still apply.

rng = random.Random(114)
edges = [0, 1, 2, 3, top-1, top, top+1, mod-2, mod-1]
samples = 0
for a in edges + [rng.getrandbits(64) for _ in range(15)]:
    b = rng.getrandbits(64) or 1
    c = rng.getrandbits(64)
    body = f"wrapping_sub(wrapping_mul(s, {a:#x}), wrapping_sub(wrapping_mul({(-b)%mod:#x}, x), {c:#x}))"
    if a % 2 == 0:
        invoke(program(given, body), error=431, coeff=(a, b, c))
        invoke(program(loss, body))
        continue
    invoke(program(keep, body), error=433, coeff=(a, b, c))
    # Independent Python integer oracle for both directions at full width.
    inv = pow(a, -1, mod)
    tests = []
    for s in edges + [rng.getrandbits(64) for _ in range(7)]:
        x = rng.getrandbits(64)
        y = (a*s+b*x+c) % mod
        t = (inv*(s-b*x-c)) % mod
        tests.append(f"if f({s:#x}, {x:#x}) != {y:#x} {{ return 1 }}")
        tests.append(f"if undo({s:#x}, {x:#x}) != {t:#x} {{ return 2 }}")
        samples += 1
    invoke(program(given, body).replace(main, "fn main() -> i32 {\n" + "\n".join(tests) + "\n0 }"), "build")

stress = fixture.read_text().split("fn main")[0] + """
@information_preserving(inverse = untoggle)
fn toggle(s: i64) -> i64 { s ^ 42 }

fn main() -> i32 with Mut, Div, Panic {
    var i: i64 = 0
    while i < 256 {
        var j: i64 = 0
        while j < 256 {
            let s = i ^ 0x8000000000000000
            let x = j ^ 0xffffffffffffffff
            if decode(encode(s, x), x) != s || encode(decode(s, x), x) != s { return 1 }
            if undo(flip(s, x)) != s || flip(undo(s), x) != s { return 2 }
            if untoggle(toggle(i)) != i { return 3 }
            j = j + 1
        }
        i = i + 1
    }
    0
}
"""
invoke(stress, "build")
print(f"HR114_NATIVE_PASS cases={cases} collisions={collisions} oracle_pairs={samples} pairs=65536", flush=True)

with TemporaryDirectory() as tmp:
    example = Path(tmp, "Example.lean")
    certify(compiler, fixture, example)
    if example.read_bytes() != fixture.with_name("Certificate.lean").read_bytes():
        raise RuntimeError("certificate drift")
    src = Path(tmp, "mixed.sio")
    src.write_text(stress)
    mixed = Path(tmp, "Mixed.lean")
    certify(compiler, src, mixed)
    if mixed.read_text().count("theorem roundtrip") != 4:
        raise RuntimeError("mixed certificate missing terms")
    env = dict(os.environ, LEAN_PATH=tmp)
    for name in ("SCInformationContract", "SCInformationInverse", "SCInformationAffine"):
        subprocess.run(["lean", "-o", f"{tmp}/{name}.olean", f"{name}.lean"],
                       cwd="formal", env=env, check=True)
    proof = example.read_text()
    # Change both references to k, then change just the generated offset.
    for before, after in (("12297829382473034411", "12297829382473034413"),
                          ("(.left 5 .side)", "(.left 4 .side)"),
                          ("(.left 3 .state)", "(.left 2 .state)")):
        if before not in proof:
            raise RuntimeError(before)
        example.write_text(proof.replace(before, after))
        bad = subprocess.run(["lean", example], cwd="formal", env=env,
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if bad.returncode != 1 or "rfl" not in bad.stdout:
            raise RuntimeError(bad.stdout)
for tree in ("* s x = * 1 - s 0", "+ s 1 = s", "+ s 1 = * x s", "^ s 1 = * 1 s"):
    try:
        render("SIO_AFFINE_V1 f g 1 " + tree, "test")
    except ValueError:
        continue
    raise RuntimeError(tree)
print("HR114_PROOF_PASS mutations_rejected=3 malformed=4")
