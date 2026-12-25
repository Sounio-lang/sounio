"""Native round trips, negative checks and certificate mutation tests."""
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from certify_inverse import certify, render

compiler = Path(os.environ["MADAROS_RAW_BIN"]).resolve()
fixture = Path("tests/fixtures/hr113/inverse.sio")
routes = ("check", "build", "compile", "--native-v2-compile")
cases = 0


def invoke(text, route, error=None, module=None):
    global cases
    with TemporaryDirectory() as tmp:
        src = Path(tmp, "probe.sio")
        src.write_text(text)
        env = dict(os.environ, SOUNIO_INFO_CERT="1")
        if module:
            Path(tmp, "inverse_lib.sio").write_text(module)
            env["SOUNIO_STDLIB_PATH"] = tmp
        out = Path(tmp, "prog")
        cmd = [compiler, route, src]
        if route != "check":
            cmd.extend(["-o", out])
        run = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=60)
        log = run.stdout
        if error:
            ok = run.returncode == 1 and error in log and not out.exists()
        else:
            ok = run.returncode == 0 and ("check: OK" in log if route == "check" else out.exists())
        if not ok:
            raise RuntimeError(f"{route} expected {error}, got {run.returncode}\n{text[:500]}\n{log[-1200:]}")
        if out.exists():
            out.chmod(0o700)
            subprocess.run([out], check=True, timeout=15)
        cases += 1
        return log


main = "fn main() -> i32 { 0 }\n"
unary = "@information_preserving(inverse = undo)\nfn f(s: i64) -> i64 { s ^ 5 }\n"
dup = "fn undo(y: i64) -> i64 { y }\n"
binary = "@information_preserving(given = x, inverse = undo)\npub fn f(s: i64, x: i64) -> i64 { s ^ x }\n"
caller = "use inverse_lib::{f, undo}\nfn main() -> i32 { if undo(f(42, 7), 7) != 42 { return 1 } 0 }\n"
for route in routes:
    invoke(fixture.read_text(), route)
    invoke(caller, route, module=binary)
    for call in ("unmask(1)", "restore(1, 2)"):
        wrong = fixture.read_text().split("fn main")[0]
        invoke(wrong + f"fn main() -> i32 {{ let k = {call} 0 }}\n", route, "error[E010]")
    for bad, code in (
        (unary + dup, 434), (dup + unary, 434), (unary + unary.replace("fn f", "fn g"), 434),
        (unary.replace("undo", "f"), 434), (unary.replace("undo", "_Mbad"), 434),
        (unary.replace("s ^ 5", "s & 5"), 431),
        (binary.replace("given = x, ", ""), 433),
        (binary.replace("given = x", "given = s"), 429),
        (unary.replace("preserving", "erasing"), 429),
        (unary.replace("s ^ 5", "s + 5"), 430),
    ):
        invoke(bad + main, route, f"error[E{code}]")

# Compare both directions with a separate direct oracle, including sign bits.
stress = fixture.read_text().split("fn main")[0] + """
@information_preserving(given = pad, inverse = unpack)
fn pack(s: i64, pad: i64) -> i64 { (s ^ (pad | 5)) ^ 0x8000000000000000 }

fn main() -> i32 with Mut, Div, Panic {
    var i: i64 = 0
    while i < 256 {
        var j: i64 = 0
        while j < 256 {
            let s = i ^ 0x8000000000000000
            let x = j ^ 0x8000000000000000
            if undo_mix(mix(s, x), x) != s || mix(undo_mix(s, x), x) != s { return 1 }
            if unpack(pack(s, x), x) != s || pack(unpack(s, x), x) != s { return 2 }
            if unpack(s, x) != (i ^ (x | 5)) { return 3 }
            if unmask(mask(i, j), j) != i || restore(cancel(i, j)) != i { return 4 }
            j = j + 1
        }
        i = i + 1
    }
    0
}
"""
invoke(stress, "build")
with TemporaryDirectory() as tmp:
    source = Path(tmp, "stress.sio")
    source.write_text(stress)
    output = Path(tmp, "Proof.lean")
    example = Path(tmp, "Example.lean")
    certify(compiler, fixture, example)
    if example.read_bytes() != fixture.with_name("Certificate.lean").read_bytes():
        raise RuntimeError("example certificate drift")
    certify(compiler, source, output)
    proof = output.read_text()
    if proof.count("theorem roundtrip") != 5:
        raise RuntimeError(proof)
    # Replace just the inverse, keeping the source and theorem unchanged.
    mutated = proof.replace("def output0 : Term := (.xor .state (.lit 42))",
                            "def output0 : Term := (.xor .state (.lit 43))")
    if mutated == proof:
        raise RuntimeError("missing expected inverse tree")
    env = dict(os.environ, LEAN_PATH=tmp)
    for mod in ("SCInformationContract", "SCInformationInverse"):
        subprocess.run(["lean", "-o", f"{tmp}/{mod}.olean", f"{mod}.lean"],
                       cwd="formal", env=env, check=True)
    # A forged forward tree that drops state must also fail.
    erased = proof.replace("def input0 : Term := (.xor .state (.lit 42))",
                           "def input0 : Term := (.xor .state .state)")
    for invalid in (mutated, erased):
        output.write_text(invalid)
        bad = subprocess.run(["lean", output], cwd="formal", env=env,
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if bad.returncode != 1 or "rfl" not in bad.stdout:
            raise RuntimeError(bad.stdout)
for log in ("", "SIO_INFO_V1 a b 1 s = ^ s", "SIO_INFO_V1 a b 1 s = s junk",
            "SIO_INFO_V1 a b 1 s = 9223372036854775808"):
    try:
        render(log, "test")
    except ValueError:
        continue
    raise RuntimeError(log)
print(f"HR113_PASS cases={cases} pairs=65536 mutations_rejected=2 malformed=4")
