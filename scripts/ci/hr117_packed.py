"""Exhaust widths × offsets against an independent 128-bit insertion."""
import os
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from certify_inverse import certify, render
from packed_layout import Layout

compiler = Path(os.environ["MADAROS_RAW_BIN"]).resolve()
fixture = Path("tests/fixtures/hr117/packed.sio")
rng = random.Random(117)
mask = (1 << 64) - 1
attr = "@information_recoverable(record = save, inverse = undo, pack = put, unpack = get)"


def run(src, route="build", error=None):
    out = src.with_suffix(".elf")
    out.unlink(missing_ok=True)
    cmd = [compiler, route, src]
    if route != "check":
        cmd.extend(["-o", out])
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=120, env=dict(os.environ, SOUNIO_INFO_CERT="1"))
    if error:
        if p.returncode != 1 or f"error[E{error}]" not in p.stdout or out.exists():
            raise ValueError(p.stdout[-900:])
    elif p.returncode:
        raise ValueError(p.stdout[-900:])
    elif route != "check":
        out.chmod(0o700)
        subprocess.run([out], check=True, timeout=10)
    return p.stdout


def check_layout(d):
    for n in (0, 1, 63, 64, 65, 131):
        layout = Layout(d, n)
        plan = layout.plan()
        depths = plan["even_depth"], plan["odd_depth"]
        assert sum(depths) == (n*d + 63)//64
        for i in range(n):
            lanes = layout.access(i)
            assert len(lanes) == len({bank for bank, _, _ in lanes})
            assert all(0 <= row < depths[bank] for bank, row, _ in lanes)
            field = sum(bits << (64 * (2*row + bank)) for bank, row, bits in lanes)
            assert field == ((1 << d) - 1) << (i*d)


def banked(d, n):
    return f"""
{attr}
fn f(s: i64) -> i64 {{ wrapping_mul(s, {hex((1<<d)&mask)}) }}
{Layout(d, n).banked_sounio()}
fn main() -> i32 with Mut, Panic {{
    var i: i64 = 0
    while i < {n} {{
        store_record(i, 0xffffffffffffffff)
        i = i + 1
    }}
    while i > 0 {{
        i = i - 1
        store_record(i, wrapping_mul(i, 0x9e3779b97f4a7c15))
    }}
    while i < {n} {{
        if load_record(i) != (wrapping_mul(i, 0x9e3779b97f4a7c15) & {hex((1<<d)-1)}) {{ return 1 }}
        i = i + 1
    }}
    0
}}
"""


def program(d):
    code = [attr, f"fn f(s: i64) -> i64 {{ wrapping_mul(s, {hex((1<<d)&mask)}) }}",
            "fn main() -> i32 {"]
    field = (1 << d) - 1
    for o in range(64):
        old, tag = rng.getrandbits(128), rng.getrandbits(64)
        after = (old & ~(field << o)) | ((tag & field) << o)
        args = f"{hex(old & mask)}, {hex(old >> 64)}, {o + 64}"
        code.extend([f"let p{o} = put({args}, {hex(tag)})",
                     f"if p{o}.0 != {hex(after & mask)} || p{o}.1 != {hex(after >> 64)} {{ return {o+1} }}",
                     f"if get({args}) != {hex((old >> o) & field)} {{ return {o+65} }}"])
    return "\n".join(code + ["0", "}"]) + "\n"


with TemporaryDirectory() as tmp:
    src = Path(tmp, "test.sio")
    src.write_text(fixture.read_text())
    log = run(src, "check")
    run(src)
    run(src, "compile")
    run(src, "--native-v2-compile")
    certify(compiler, fixture, Path(tmp, "cert.lean"))
    for d in range(65):
        check_layout(d)
        src.write_text(program(d))
        run(src)
        src.write_text(banked(d, 131))
        run(src)
    src.write_text(banked(5, 9))
    run(src)
    print("HR117_BANKS_PASS widths=65 single_word=1")
    print("HR117_NATIVE_PASS widths=65 offsets=64 cases=4160")
    assert Path(tmp, "cert.lean").read_bytes() == fixture.with_name("Certificate.lean").read_bytes()
    minimal = attr + "\nfn f(s: i64) -> i64 { wrapping_mul(s, 2) }\nfn main() -> i32 { 0 }\n"
    for wrong, error in [("put", 438), ("put, unpack = put", 434),
                         ("undo, unpack = get", 434), ("put, unpack = f", 434)]:
        src.write_text(minimal.replace("put, unpack = get", wrong))
        for route in ("check", "build", "compile", "--native-v2-compile"):
            run(src, route, error)

    marker = "SIO_PACK_V1 pipeline put get 5"
    assert log.count(marker) == 1
    for bad in (log.replace(marker, marker[:-1] + "4"), log.replace(marker, marker + " __tag"),
                log.replace(marker, marker.replace("pipeline", "other"))):
        try:
            render(bad, "0"*64)
        except ValueError:
            continue
        raise AssertionError("accepted a malformed packing trace")

    # Replay actual changed terms against the Lean definitions, independently of recovery.
    env = dict(os.environ, LEAN_PATH=tmp)
    subprocess.run(["lean", "-o", Path(tmp, "SCInformationPacked.olean"), "SCInformationPacked.lean"],
                   cwd="formal", env=env, check=True)
    for before, after in (("< 31", "< 30"), ("> > 31 1", "> > 31 2"), ("< < __hi 1", "< < __hi 2")):
        proof, _ = render(log.replace(before, after), "0"*64)
        decls = [ln for ln in proof.splitlines() if ln.startswith(
            ("def store", "def load", "theorem writer", "theorem reader"))]
        mutant = Path(tmp, "Mutant.lean")
        mutant.write_text("import SCInformationPacked\nopen Sounio Sounio.SCInformationPacked\n"
                          + "\n".join(decls) + "\n")
        result = subprocess.run(["lean", mutant], cwd="formal", env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        if result.returncode != 1 or "rfl" not in result.stdout:
            raise ValueError(result.stdout[:500])
    print("HR117_NEGATIVE_PASS routes=16 malformed=3 lean_mutations=3")
