"""Generate deterministic tuple-return programs and check both native engines.

Each program keeps a previous return alive across another call. The expected
fields are literals computed in Python, never copied from either compiler.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile


def program(case, rows):
    width = case % 8 + 1
    params = ", ".join(f"a{i}: i64" for i in range(width))
    args = ", ".join(f"a{i}" for i in range(width))
    expr = " + ".join(f"a{i} * {i + 1}" for i in range(width))
    value = f"ctor({args})"
    body = f"return ({value}, a0)" if case % 3 else f"let p = {value}\n    return (p, a0)"
    code = [f"""struct Item {{ tag: i64, sample: f64 }}
fn ctor({params}) -> Item with Mut {{
    var p: Item = Item {{ tag: {expr}, sample: (a0 as f64) + 0.25 }}
    return p
}}
fn pair({params}) -> (Item, i64) with Mut {{
    {body}
}}
fn main() -> i32 with IO, Mut {{
"""]
    for row in rows:
        vals = [case * 101 + row * 19 + j * 11 + 1 for j in range(width)]
        want = sum((j + 1) * v for j, v in enumerate(vals))
        code.append(f"    let t{row} = pair({', '.join(map(str, vals))})\n")
        second = [v + 7 for v in reversed(vals)]
        code.append(f"    let u{row} = pair({', '.join(map(str, second))})\n")
        reverse = sum((j + 1) * v for j, v in enumerate(second))
        if want == reverse or vals[0] == second[0]:
            raise ValueError("live returns must have distinct tags and adjacent fields")
        for var, tag, adjacent in [(f't{row}', want, vals[0]), (f'u{row}', reverse, second[0])]:
            code.append(f"    if {var}.0.tag != {tag} || {var}.0.sample != {adjacent}.25 "
                        f"|| {var}.1 != {adjacent} {{ return 1 }}\n")
    code.append(f'    println("SRET {case} OK")\n    0\n}}\n')
    return ''.join(code)


def verify(case, args, engines):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"tuple_{case}.sio"
        def trial(rows):
            src.write_text(program(case, rows))
            for name, compiler, flags in engines:
                elf = Path(tmp) / name
                elf.unlink(missing_ok=True)
                step = "build"
                try:
                    build = subprocess.run([compiler, src, *flags, elf], capture_output=True, timeout=60)
                    if build.returncode or not elf.is_file():
                        return name, step, build.returncode, (build.stdout + build.stderr)[-400:]
                    elf.chmod(0o700)
                    step = "execute"
                    run = subprocess.run([elf], capture_output=True, timeout=10)
                    if run.returncode or run.stdout != f"SRET {case} OK\n".encode():
                        return name, step, run.returncode, run.stdout[:200]
                except subprocess.TimeoutExpired:
                    return name, step, "timeout", b""
            return None

        rows = list(range(args.rows))
        error = trial(rows)
        if error:
            args.failures.mkdir(parents=True, exist_ok=True)
            (args.failures / src.name).write_text(program(case, rows))
            for row in reversed(rows.copy()):
                subset = [i for i in rows if i != row]
                if subset and trial(subset) == error:
                    rows = subset
            (args.failures / ("reduced_" + src.name)).write_text(program(case, rows))
            print(case, error, rows, flush=True)
            return False
        return True


def main(*, differential=True):
    parser = argparse.ArgumentParser(description=__doc__ if differential else "Check Madaros against computed tuple fields.")
    if differential:
        parser.add_argument("lean", type=Path)
    parser.add_argument("madaros", type=Path)
    parser.add_argument("failures", type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if min(args.count, args.rows, args.jobs) < 1 or args.start < 0:
        parser.error("expected nonempty corpus and nonnegative offset")
    engines = [("madaros", args.madaros, ["-o"])]
    if differential:
        engines.append(("lean", args.lean, []))
    with ThreadPoolExecutor(args.jobs) as pool:
        passed = sum(pool.map(lambda i: verify(i, args, engines), range(args.start, args.start + args.count)))
    print(f"SRET programs={args.count} passed={passed} tuple checks per engine={passed * args.rows * 2}")
    raise SystemExit(int(passed != args.count))


if __name__ == "__main__":
    main()
