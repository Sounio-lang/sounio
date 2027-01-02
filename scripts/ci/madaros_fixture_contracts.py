"""Replay nonstandard fixture contracts without changing the historical sources."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


# The historical headers describe different compiler generations. Require
# the current reason, including concrete types, and a positive partner.
CASES = {
    "compile-fail/turbofish_bound_violation": (
        ["error[E315]", "type argument `()` does not implement trait `Default`"],
        "make_default<T: Default>", "make_default<T>"),
    "ui/resolve/enum_variant_undefined": (
        ["unresolved identifiers (1 total, first 8): `Yellow`"],
        "Color::Yellow", "Color::Green"),
    "ui/resolve/undefined_type": (
        ["error[E009]", "expected Unknown", "found i64"],
        "x: Unknown", "x: i64"),
    "ui/type/enum_wrong_data": (
        ["error[E009]", "expected i32", "found string"],
        'Option::Some("not an int")', "Option::Some(7)"),
}


def check(compiler, work):
    def compile_case(source, patterns=(), **env):
        elf = work / "program"
        elf.unlink(missing_ok=True)
        run = subprocess.run([compiler, source, "-o", elf], env={**os.environ, **env},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=60)
        if patterns:
            if run.returncode != 1 or elf.exists() or not all(p in run.stdout for p in patterns):
                raise SystemExit(f"wrong refusal for {source}: {run.returncode}\n{run.stdout}")
        else:
            if run.returncode or not elf.is_file():
                raise SystemExit(f"failed positive control for {source}\n{run.stdout}")
            elf.chmod(0o700)
            subprocess.run([elf], timeout=10, check=True)
    for path, (patterns, old, new) in CASES.items():
        source = Path("tests", path + ".sio")
        compile_case(source, patterns)
        text = source.read_text()
        if text.count(old) != 1:
            raise SystemExit(f"ambiguous control for {source}")
        partner = work / source.name
        partner.write_text(text.replace(old, new))
        compile_case(partner)
        print("verified refusal and partner", path)

    force = Path("tests/compile-fail/correlated_force_fires_on_independent.sio")
    if os.getenv("SOUNIO_FORCE_CORRELATED"):
        raise SystemExit("FORCE must be confined to the negative control")
    compile_case(force)
    compile_case(force, ["error[E236]", "with Correlated"], SOUNIO_FORCE_CORRELATED="1")
    print("verified correlated control in both modes")

    fixture = Path("tests/run-pass/format_idempotent.sio")
    output = work / "formatted.sio"
    first = subprocess.check_output(["bin/souc", "format", fixture], timeout=30)
    output.write_bytes(first)
    if not first or first != subprocess.check_output(["bin/souc", "format", output], timeout=30):
        raise SystemExit("formatter failed idempotence")
    print("verified formatter fixture")


# Each negative has a one-edit positive partner. These check the actual
# graph, type or effect carried by the program, never a claim in a comment.
REPAIRS = {
    "causal_collider_conditioned": ("x, y | m", "x, y"),
    "causal_hidden_fork": ("x, y)", "x, y | u)"),
    "causal_unblocked_chain": ("x, y)", "x, y | z)"),
    "outcome_token_double_observation": ("let treatment = measure_outcome(token, 2)", ""),
    "light_speed_refinement": ("300000000", "299792458"),
    "sealed_observable_call": ("fn sealed()", "fn sealed() with IO"),
    "borrowed_mutation_missing_effect": ("bump(x: &!i64)", "bump(x: &!i64) with Mut"),
    "important_linear_use": ("var imp = Important { data: 99 }",
                             "var imp = Important { data: 99 }\n    let n = consume(imp)"),
    "kernel_noise_io": ("with GPU, IO { println(n) }", "with GPU {}"),
}


def paired_controls(madaros, lean, work):
    for name, (old, new) in REPAIRS.items():
        src = Path("tests/compile-fail", name + ".sio")
        text = src.read_text()
        if text.count(old) != 1:
            raise SystemExit(f"ambiguous repair for {name}")
        pattern = text.splitlines()[1].removeprefix("//@ error-pattern: ")
        if not pattern or pattern == text.splitlines()[1]:
            raise SystemExit(f"missing refusal for {name}")
        partner = work / src.name
        partner.write_text(text.replace(old, new))
        for compiler, flags in [(madaros, ["-o"]), (lean, [])]:
            elf = work / "pair"
            elf.unlink(missing_ok=True)
            result = subprocess.run([compiler, src, *flags, elf], timeout=60, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode != 1 or pattern not in result.stdout or elf.exists():
                raise SystemExit(f"wrong refusal for {name} on {compiler}\n{result.stdout}")
            subprocess.run([compiler, partner, *flags, elf], timeout=60,
                           check=True, stdout=subprocess.DEVNULL)
            elf.chmod(0o700)
            subprocess.run([elf], timeout=10, check=True)
        print("both engines verified", name)


# Both current engines support these programs. Keep the historical headers
# untouched, and make the observable result of each operation mandatory.
POSITIVE = {
    "compile-fail/door1_stack_frame_too_large": (
        "a7[65534] = 2",
        "a7[65534] = 2\n    if a0[0] != 1 || a7[65534] != 2 { return 1 }"),
    "ui/resolve/shadow_builtin": (
        "fn main() {\n    let x = bool()",
        "fn main() -> i32 {\n    if bool() != 42 { return 1 }\n    0"),
    "ui/resolve/use_before_def": (
        "fn main() {\n    helper()\n}\n\nfn helper() {}",
        "fn main() -> i32 { helper() - 42 }\n\nfn helper() -> i32 { 42 }"),
}


def positive_controls(madaros, lean, work):
    for name, (old, new) in POSITIVE.items():
        src = Path("tests", name + ".sio")
        text = src.read_text()
        if text.count(old) != 1:
            raise SystemExit(f"ambiguous control for {name}")
        partner = work / src.name
        partner.write_text(text.replace(old, new))
        for compiler, flags in [(madaros, ["-o"]), (lean, [])]:
            for source in (src, partner):
                elf = work / "positive"
                elf.unlink(missing_ok=True)
                subprocess.run([compiler, source, *flags, elf], timeout=60, check=True,
                               stdout=subprocess.DEVNULL)
                elf.chmod(0o700)
                subprocess.run([elf], check=True, timeout=10)
        print("verified positive control", name)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(sys.argv[1], Path(tmp))
        paired_controls(sys.argv[1], sys.argv[2], Path(tmp))
        positive_controls(sys.argv[1], sys.argv[2], Path(tmp))
