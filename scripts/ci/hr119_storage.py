"""Check native U250 selection against HR11.8 HLS inputs and Vivado mapping."""
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from certify_inverse import certify
from packed_hls import Layout, kernel, testbench

compiler = Path(os.environ["MADAROS_RAW_BIN"]).resolve()
example = Path("examples/fpga/hr119_records.sio")
fixture = example.read_text()
evidence = json.loads(Path("docs/evidence/hr118.json").read_text())


def invoke(tmp, text, route="compile", error=None):
    src = tmp / "probe.sio"
    src.write_text(text)
    out = tmp / "generated.cpp"
    out.unlink(missing_ok=True)
    argv = [compiler, route, src]
    if route != "check":
        argv.extend(["-t", "fpga-u250", "-o", out])
    run = subprocess.run(argv, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=90)
    if error:
        if not run.returncode or error not in run.stdout or out.exists():
            raise AssertionError((text[:300], run.returncode, run.stdout[-700:]))
        return
    if run.returncode:
        raise AssertionError((text[:300], run.stdout[-700:]))
    plan, = [line for line in run.stdout.splitlines() if line.startswith("SIO_FPGA_STORAGE_V1 ")]
    return dict(field.split("=") for field in plan.split()[1:]), out.read_text()


def predict(n, d, family):
    """Enumerate uniform primitive modes and rank exact fractions of the budget."""
    def tiles(depth, width, ram):
        if ram == "uram":
            return -(-depth // 4096)
        modes = [(512, 72), (1024, 36), (2048, 18), (4096, 9),
                 (8192, 4), (16384, 2), (32768, 1)]
        return min((-(-depth // rows)) * (-(-width // cols)) for rows, cols in modes)

    words = -(-n*d // 64)
    candidates = []
    for ram, capacity in (("bram", 2687), ("uram", 1280)):
        if family not in ("auto", ram):
            continue
        for kind, arrays in (("dense", [(n, d)]),
                             ("packed", [(words//2, 64), (words-words//2, 64)])):
            blocks = sum(tiles(rows, cols, ram) for rows, cols in arrays)
            if blocks <= capacity:
                candidates.append((Fraction(blocks, capacity), kind, ram, blocks))
    return min(candidates)[1:]


def compare(tmp, text, n, d, family, route="compile"):
    plan, cpp = invoke(tmp, text, route)
    assert (int(plan["records"]), int(plan["width"]), plan["ii"]) == (n, d, "1")
    layout = Layout(d, n)
    ram, kind = plan["memory"], plan["layout"]
    if d == 0:
        assert (ram, kind, plan["blocks"]) == ("none", "empty", "0")
        ram = "bram"
    else:
        assert ram in ("bram", "uram") and kind in ("dense", "packed")
        assert family in ("auto", ram)
        assert 0 < int(plan["blocks"]) <= (2687 if ram == "bram" else 1280)
    assert cpp == kernel(layout, ram, kind == "dense"), (plan, cpp[:300])
    if (n, d) == (16387, 5):
        profile = f"{kind}_{ram}"
        assert plan["model"] == "hr118"
        assert sha256(cpp.encode()).hexdigest() == evidence["inputs"][profile+".cpp"]
        def rank(item):
            name, data = item
            assert all(loop["PipelineII"] == 1 for loop in data["loops"].values())
            cells = data["vivado_ooc"]
            return ((cells["RAMB36E2"] - 1)/2687 + cells["URAM288"]/1280, cells["LUT"])
        candidates = [(k, v) for k, v in evidence["variants"].items()
                      if family == "auto" or k.endswith(family)]
        assert min(candidates, key=rank)[0] == profile
        assert int(plan["blocks"]) == (4 if ram == "bram" else 2)
        tb = tmp/"tb.cpp"
        tb.write_text(testbench(layout))
        assert sha256(tb.read_bytes()).hexdigest() == evidence["inputs"]["tb.cpp"]
        subprocess.run(["g++", "-O2", tmp/"generated.cpp", tb, "-o", tmp/"sim"], check=True)
        subprocess.run([tmp/"sim"], check=True, timeout=10)
    else:
        assert plan["model"] == "geometry"
        if d:
            assert (kind, ram, int(plan["blocks"])) == predict(n, d, family)
    return kind, plan["memory"]


def program(d, n, family):
    option = "" if family == "auto" else f", memory = {family}"
    return f"""@information_recoverable(record = save, inverse = undo, pack = put, unpack = get)
@storage(auto, records = {n}{option})
@pipeline(ii = 1)
fn scale(s: i64) -> i64 {{ wrapping_mul(s, {hex((1 << d) % (1 << 64))}) }}
fn main() -> i32 {{ 0 }}
"""


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    assert certify(compiler, example, tmp/"Cert.lean") == [["scale", "put", "get", "5"]]
    assert (tmp/"Cert.lean").read_bytes() == Path("tests/fixtures/hr119/Certificate.lean").read_bytes()
    for family in ("auto", "bram", "uram"):
        text = fixture if family == "auto" else fixture.replace("(auto)", f"(auto, memory = {family})")
        for route in ("compile", "--native-v2-compile"):
            compare(tmp, text, 16387, 5, family, route)
    print("HR119_REPLAY_PASS families=3 routes=2")
    holdout = Path("tests/fixtures/hr119/holdout.sio").read_text()
    assert compare(tmp, holdout, 16385, 9, "auto") == ("packed", "uram")
    print("HR119_HOLDOUT_PLAN_PASS")
    selected = set()
    for d in range(65):
        for family in ("auto", "bram", "uram"):
            n = 32771
            selected.add(compare(tmp, program(d, n, family), n, d, family))
    print("HR119_WIDTHS_PASS cases=195", sorted(selected))
    for n, d, family, expected in [
        (1, 1, "auto", ("dense", "bram")),
        (4096, 5, "uram", ("dense", "uram")),
        (4097, 5, "uram", ("dense", "uram")),
        (8193, 5, "uram", ("packed", "uram")),
        (16384, 64, "uram", ("dense", "uram")),
        (16777216, 0, "auto", ("empty", "none")),
        (1280*4096, 64, "auto", ("dense", "uram")),
    ]:
        assert compare(tmp, program(d, n, family), n, d, family) == expected, (n,d,family)
    cases = [
        (fixture.replace("auto", "random"), "E439"),
        (fixture.replace("@pipeline(ii = 1)", ""), "E439"),
        (fixture.replace("ii = 1", "ii = 2"), "E439"),
        (fixture.replace(", pack = put, unpack = get", ""), "E439"),
        (fixture.replace("auto", "auto, memory = hbm"), "E439"),
        (fixture.replace("@storage(auto)", "@storage(auto) @storage(auto)"), "E439"),
        (program(5, 0, "auto"), "E439"),
        (program(5, 16777217, "auto"), "E439"),
        (program(64, 1280*4096+1, "auto"), "E440"),
        (program(64, 2687*512+1, "bram"), "E440"),
        (fixture + "\n@persistent fn svc(s: &![i64; 1]) with Mut, Panic { s[0] = 1 }\n", "E425"),
        (fixture + "\n@information_recoverable(record = t, inverse = u, pack = w, unpack = r)\n"
                   "@storage(auto) @pipeline(ii = 1) fn duplicate(s: i64) -> i64 { wrapping_mul(s, 2) }\n", "E425"),
    ]
    for text, error in cases:
        for route in ("compile", "--native-v2-compile"):
            invoke(tmp, text, route, error)
    print(f"HR119_BOUNDARY_PASS positive=7 negative={len(cases)*2}")
