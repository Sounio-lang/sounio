"""Native and Lean checks of composed affine pipelines and global recovery."""
import os
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from certify_inverse import certify, render

compiler = Path(os.environ["MADAROS_RAW_BIN"]).resolve()
fixture = Path("tests/fixtures/hr116/pipeline.sio")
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
stage = "fn step(s: i64) -> i64 { wrapping_mul(s, 3) }\n"
side = "fn shift(s: i64, pad: i64) -> i64 { wrapping_add(s, pad) }\n"


def pipeline(body, defs=stage, contract=attr):
    return f"{contract}\nfn f(s: i64, x: i64) -> i64 {{ {body} }}\n" + defs + main


caller = """use record_lib::{pipeline, checkpoint, restore}
fn main() -> i32 {
    let s = 0xf800000000000005
    if pipeline(s) != 480 || checkpoint(s) != 31 || restore(480, 31) != s { return 1 }
    0
}
"""
for route in ("check", "build", "compile", "--native-v2-compile"):
    invoke(fixture.read_text(), route)
    invoke(caller, route, module=fixture.read_text().split("fn scale40")[0])
    for invalid, code in (
        (pipeline("let a = step(s)\nstep(s)"), 437),
        (pipeline("let a = step(s)\nstep(x)"), 437),
        (pipeline("let a = step(s)\nstep(a)", stage + stage), 437),
        (pipeline("step(s)", stage.replace("wrapping_mul(s, 3)", "s + 2")), 437),
        (pipeline("step(s)", stage.replace("s, 3", "s, s")), 437),
        (pipeline("step(s)", stage.replace("-> i64", "-> i64 with IO")), 437),
        (pipeline("step(s)", stage.replace("s: i64", "s: i32")), 437),
        (pipeline("step(s)", stage.replace("wrapping_mul(s, 3)", "step(s)")), 437),
        (pipeline("shift(s, x)", side), 436),
        (pipeline("shift(s, s)", side), 437),
        (pipeline("shift(s)", side), 437),
        (pipeline("f(s, x)"), 437),
        (pipeline("step(s)", contract=attr.replace("save", "step")), 434),
        (pipeline("step(s)", stage + "fn wrapping_add(a: i64, b: i64) -> i64 { a }\n"), 435),
    ):
        invoke(invalid, route, code)

# The 65th stage must fail even when spread across let statements.
def chain(n):
    steps = [f"let v{i+1} = step(v{i})" for i in range(1, n)]
    return pipeline("\n".join(["let v1 = step(s)", *steps, f"v{n}"]))


invoke(chain(64), "build")
invoke(chain(65), error=437)

# Ordinary stage-by-stage integer evaluation, independent of normalization.
# Split each desired width across two multipliers and overrun for d=64.
mask = (1 << 64) - 1
rng = random.Random(116)
sources = []
samples = 0
for d in range(65):
    split = (40, 40) if d == 64 else (d // 2, d - d // 2)
    coeffs = [(((rng.getrandbits(64) | 1) << shift) & mask,
               rng.getrandbits(64), rng.getrandbits(64)) for shift in split]
    stages = []
    for j, (a, b, c) in enumerate(coeffs):
        stages.append(f"""fn part{d}_{j}(v: i64, z: i64) -> i64 {{
    wrapping_add(wrapping_mul(v, {a:#x}), wrapping_add({c:#x}, wrapping_mul({b:#x}, z)))
}}
""")
    source = "".join(stages) + f"""@information_recoverable(given = x, record = save{d}, inverse = undo{d})
fn pipe{d}(s: i64, x: i64) -> i64 {{
    let t = part{d}_0(s, x)
    part{d}_1(t, x)
}}
"""
    sources.append(source)
    checks = []
    for s in [0, 1, mask, 1 << 63] + [rng.getrandbits(64) for _ in range(12)]:
        x = rng.getrandbits(64)
        y = s
        for a, b, c in coeffs:
            y = (a*y+b*x+c) & mask
        tag = s >> (64-d)
        args = f"{y:#x}, {x:#x}" + (f", {tag:#x}" if d else "")
        checks.append(f"if pipe{d}({s:#x}, {x:#x}) != {y:#x} {{ return 1 }}")
        checks.append(f"if save{d}({s:#x}) != {tag:#x} {{ return 2 }}")
        checks.append(f"if undo{d}({args}) != {s:#x} {{ return 3 }}")
        samples += 1
    invoke(source + "fn main() -> i32 {\n" + "\n".join(checks) + "\n0 }", "build")

invoke(fixture.read_text().split("fn main")[0] + """
fn main() -> i32 with Mut, Panic, Div {
    var i: i64 = 0
    while i < 2048 {
        var j: i64 = 0
        while j < 32 {
            let s = i | (j << 59)
            if pipeline(s) != pipeline(i) || checkpoint(s) != j { return 1 }
            if restore(pipeline(i), j) != s { return 2 }
            j = j + 1
        }
        i = i + 1
    }
    0
}
""", "build")
print(f"HR116_NATIVE_PASS cases={cases} widths=65 oracle_pairs={samples} fiber_states=65536", flush=True)

with TemporaryDirectory() as tmp:
    example = Path(tmp, "Example.lean")
    certify(compiler, fixture, example)
    if example.read_bytes() != fixture.with_name("Certificate.lean").read_bytes():
        raise RuntimeError("pipeline certificate drift")
    src = Path(tmp, "widths.sio")
    src.write_text("\n".join(sources) + """
@information_recoverable(record = saved_direct, inverse = recover_direct)
fn direct(s: i64) -> i64 { wrapping_mul(2, s) }
""" + chain(64))
    output = Path(tmp, "Widths.lean")
    certify(compiler, src, output)
    proof = output.read_text()
    if proof.count("theorem optimal") != 67:
        raise RuntimeError("incomplete mixed certificate")
    for d in range(65):
        entry = f"-- pipe{d} -> save{d}, undo{d} ({d} {'bit' if d == 1 else 'bits'})"
        if entry not in proof:
            raise RuntimeError(f"incorrect width for {d}")
    env = dict(os.environ, LEAN_PATH=tmp)
    for name in ("SCInformationContract", "SCInformationInverse", "SCInformationAffine",
                 "SCInformationRecovery", "SCInformationPipeline"):
        subprocess.run(["lean", "-o", f"{tmp}/{name}.olean", f"{name}.lean"],
                       cwd="formal", env=env, check=True)
    original = example.read_text()
    # Noncommuting stages, deleted stage, incorrect side cancellation,
    # narrowed record, incorrect full-loss claim and wrong decoder weight.
    for before, after in (
        ("[(.add (.left 3 .state) .side), (.left 4 .state)]",
         "[(.left 4 .state), (.add (.left 3 .state) .side)]"),
        ("(.right .state 8), ", ""),
        ("(.sub .state .side)", "(.add .state .side)"),
        ("(.shr .arg 59)", "(.shr .arg 60)"),
        ("output2 64 false", "output2 63 false"),
        ("(.lit 576460752303423488)", "(.lit 576460752303423489)"),
    ):
        if before not in original:
            raise RuntimeError(before)
        example.write_text(original.replace(before, after))
        bad = subprocess.run(["lean", example], cwd="formal", env=env,
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if bad.returncode != 1 or "rfl" not in bad.stdout:
            raise RuntimeError(bad.stdout)
for tree in ("0", "65", "2 step s", "1 7 s", "1 step * s x", "1 step s = t = t junk"):
    try:
        render("SIO_PIPELINE_V1 f save g 1 64 " + tree, "test")
    except ValueError:
        continue
    raise RuntimeError(tree)
print("HR116_PROOF_PASS widths=65 max_stages=64 mutations_rejected=6 malformed=6")
