"""Exercise actual compiler entry points and independently replay diagnostics."""
import itertools
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

compiler = Path(sys.argv[1]).resolve()
fixture = Path("tests/fixtures/hr112/contracts.sio").read_text()
routes = ("check", "compile", "--native-v2-compile", "build")
keep = "@information_preserving"
given = keep + "(given = x)"
loss = "@information_erasing"
witness = re.compile(r"collision \(state,side\)=\(0,(-?\d+)\) and \((-?\d+),(-?\d+)\) -> (-?\d+)")
counts = {"accept": 0, "reject": 0, "witness": 0, "execute": 0}


def invoke(text, error=None, route="check", fn=None, imported=None):
    with TemporaryDirectory() as tmp:
        src = Path(tmp, "case.sio")
        out = Path(tmp, "case.elf")
        src.write_text(text)
        env = os.environ.copy()
        if imported:
            Path(tmp, "testcontract.sio").write_text(imported)
            env["SOUNIO_STDLIB_PATH"] = tmp
        cmd = [compiler, route, src]
        if route != "check":
            cmd.extend(["-o", out])
        run = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=60)
        log = run.stdout
        if error is None:
            ok = run.returncode == 0 and ("check: OK" in log if route == "check" else out.is_file())
        else:
            diagnostic = f"error[E{error}]" if isinstance(error, int) else error
            ok = run.returncode == 1 and diagnostic in log and not out.exists()
        if not ok:
            raise RuntimeError(f"{route} expected {error}, got {run.returncode}\n{text}\n{log[-1500:]}")
        counts["reject" if error else "accept"] += 1
        if out.exists():
            out.chmod(0o700)
            subprocess.run([out], check=True, timeout=10)
            counts["execute"] += 1
        if error in (431, 433):
            match = witness.search(log)
            if not match:
                raise RuntimeError(log)
            x, t, y, result = map(int, match.groups())
            if not (t and (x == y) == (error == 431) and fn(0, x) == fn(t, y) == result
                    and all(-(1 << 63) <= v < 1 << 63 for v in (x, t, y, result))):
                raise RuntimeError(f"invalid witness for {text}\n{log}")
            counts["witness"] += 1


def program(attr, body, sig="(s: i64, x: i64) -> i64"):
    # Deliberately unreachable from main. Elimination must not remove the check.
    return f"{attr}\nfn probe{sig} {{ {body} }}\nfn main() -> i32 {{ 0 }}\n"


for route in routes:
    invoke(fixture, route=route)
    module = "pub fn probe(s: i64, x: i64) -> i64 { s ^ x }\n"
    caller = "use testcontract::probe\nfn main() -> i32 { if probe(1, 2) == 3 { return 0 } 1 }\n"
    invoke(caller, route=route, imported=given + "\n" + module)
    invoke(caller, 433, route, lambda s, x: s ^ x, imported=keep + "\n" + module)
    invoke(program(keep, "s ^ x"), 433, route, lambda s, x: s ^ x)
    invoke(program(given, "s | x"), 431, route, lambda s, x: s | x)
    invoke(program(loss, "s ^ x"), 432, route)
    invoke(program(keep, "s + x"), 430, route)
    invoke(program(keep + "(given = s)", "s ^ x"), 429, route)

invoke(program(keep + "(given = )", "s"), "syntax appears incomplete after assignment")
for attr in (loss + "(given = x)", keep + "(given = z)",
             keep + "(x)", keep + " " + loss, given + " " + given):
    invoke(program(attr, "s"), 429)
for sig in ("(s: i32) -> i32", "(s: i64) -> i32", "(s: i64, x: i64, y: i64) -> i64",
            "(s: i64, s: i64) -> i64", "(s: i64) -> i64 with IO", "<T>(s: i64) -> i64"):
    invoke(program(keep, "s", sig), 429)
invoke(program(given, "s", "(s: i64) -> i64"), 429)
for expr in ("s - x", "s * x", "s << 1", "let y = s\n y", "probe(s, x)", "other",
             "s" + " ^ x" * 34):
    invoke(program(keep, expr), 430)
invoke(program(keep, "s | 4611686018427387904"), 431,
       fn=lambda s, x: s | (1 << 62))
invoke(program(keep, "s ^ (x & 4611686018427387904)"), 433,
       fn=lambda s, x: s ^ (x & (1 << 62)))

invoke(program(keep, "s & 9223372036854775807"), 431,
       fn=lambda s, x: s & ((1 << 63) - 1))
invoke(program(keep, "s ^ (x & 0x8000000000000000)"), 433,
       fn=lambda s, x: s ^ (x & -(1 << 63)))

# Exhaust 16 algebraic normal forms on three-bit words. Mask 5 covers both
# possible constant bits, including zero for all the higher lanes.
for flags in itertools.product((0, 1), repeat=4):
    terms = ("5", "s", "x", "(s & x)")
    expr = " ^ ".join(t for t, on in zip(terms, flags) if on) or "0"

    def value(s, x):
        c, a, b, d = flags
        return (c * 5) ^ (a * s) ^ (b * x) ^ (d * (s & x))

    outputs = [(s, x, value(s, x)) for s in range(8) for x in range(8)]
    fixed = len({(x, v) for s, x, v in outputs}) == 64
    independent = all(s == t or v != w for s, x, v in outputs for t, y, w in outputs)
    invoke(program(given, expr), None if fixed else 431, fn=value)
    invoke(program(keep, expr), None if independent else (433 if fixed else 431), fn=value)
    invoke(program(loss, expr), 432 if fixed else None)
print("HR112_CONTRACTS_PASS", *[f"{k}={v}" for k, v in counts.items()])
