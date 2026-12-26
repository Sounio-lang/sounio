"""Compare fresh Madaros diagnostics and packet bytes with the Lean fixtures."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
COMPILER = Path(os.environ["SOUC_BIN"]).resolve()


def check(path, bad, wire=None, route="--check", emit=True, require_packet=False, env=None):
    cmd = [COMPILER, route, path]
    if emit:
        cmd.append("--emit-e426-returns")
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=60, text=True, env=env)
    log = result.stdout
    errors = re.findall(r"error\[(E\d+)\]", log)
    packets = [line for line in log.splitlines() if line.startswith("E426OP2")]
    if bad:
        src = path.read_bytes()
        start = src.index(b"return choose(")
        end = src.index(b"}", start) + 1
        if f" at {start}..{end}:" not in log or "through an optional result" not in log:
            raise RuntimeError(log)
    expected = [] if wire is None else ["E426OP2 " + " ".join(map(str, wire))]
    if require_packet:
        if len(packets) != 1 or not re.fullmatch(r"E426OP2( [0-9]+)+", packets[0]):
            raise RuntimeError(log)
    elif packets != expected:
        raise RuntimeError(f"{cmd} expected packets={expected}\n{log}")
    if (result.returncode != int(bad) or errors != (["E091"] if bad else [])
            or (not bad and "check: OK" not in log)):
        raise RuntimeError(f"{cmd} expected escape={bad}, packets={expected}\n{log}")

    return log


def cache_controls(path, panel):
    cache = path.parent / "cache"
    cache.mkdir()
    env = dict(os.environ, SOUNIO_MODULE_IR_CACHE_DIR=str(cache),
               SOUNIO_MODULE_IR_CACHE_TRACE="1", SOUNIO_MODULE_TC_CACHE="1",
               SOUNIO_MODULE_IR_CACHE_READONLY="0")
    (path.parent / "helper.sio").write_text("pub fn other() -> i64 { 0 }\n")

    def program(name):
        return "use helper::other\n" + panel[name].read_text().replace(
            "main() -> i64 { 0 }", "main() -> i64 { other() }")

    path.write_text(program("c54"))
    check(path, False, emit=False, env=env)
    warm = check(path, False, require_packet=True, env=env)
    if "module_tc_cache: hits=1 misses=1" not in warm:
        raise RuntimeError(warm)
    src = program("c24")
    path.write_text(src.replace("let FALLBACK", "var FALLBACK"))
    check(path, False, emit=False, env=env)
    path.write_text(src)
    check(path, True, emit=False, env=env)
    check(path, True, emit=False, env=dict(env, SOUNIO_MODULE_TC_CACHE="0"))


def main():
    labels = {k: v["escape"] for k, v in json.loads((HERE / "labels.json").read_text()).items()}
    wires = {}
    panel = {p.stem: p for p in (HERE / "panel").glob("*.sio")}
    texts = {p.read_bytes() for p in panel.values()}
    if panel.keys() != labels.keys() or (
            len(panel), len(texts), sum(labels.values())) != (55, 50, 11):
        raise ValueError("incomplete or inconsistent panel")
    for name, path in sorted(panel.items()):
        log = check(path, labels[name], require_packet=True)
        line = next(line for line in log.splitlines() if line.startswith("E426OP2 "))
        wires[name] = list(map(int, line.split()[1:]))
        check(path, labels[name], emit=False)
    # Preserve the legacy byte-vector regression without importing any fixture AST.
    digest = hashlib.sha256(json.dumps(wires, sort_keys=True).encode()).hexdigest()
    if digest != "d03d2f05aab73dbb01193bfcf45790ffc563159816079c4ec942ffe34c75cb65":
        raise ValueError("historical OP2 packet vectors changed")
    print("OP2 panel PASS (55 packets, 50 distinct texts, 11 E091, 44 accepted, emission on/off)")
    # A distinct owner enables the local arm. Reusing the first owner
    # makes that arm impossible, despite identical selector text.
    check(panel["c24"], True, wires["c24"], route="check")
    check(panel["c54"], False, wires["c54"], route="check")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "control.sio"
        elf = Path(directory) / "output"
        for name in ("c24", "c54"):
            result = subprocess.run([COMPILER, "build", panel[name], "-o", elf],
                                    capture_output=True, timeout=60, text=True)
            log = result.stdout + result.stderr
            if (result.returncode != int(labels[name]) or elf.exists() == labels[name]
                    or ("error[E091]" in log) != labels[name] or "E426OP2" in log):
                raise RuntimeError(f"build {name}: {log}")

        # Unsupported syntax must not publish even a partial packet.
        src = panel["c24"].read_text()
        for old, new in [
            ("value: a1.value", "value: a2.value"),
            ("flag == 0", "flag != 0"),
            ("let FALLBACK", "var FALLBACK"),
            ("return choose", "let extra = 1\n    return choose"),
        ]:
            path.write_text(src.replace(old, new))
            check(path, False)

        # None as the expected wire means no packet. For these additional
        # spellings we require a packet but have no frozen Lean vector.
        branch = "if p1.flag == 0 { Some(&p1.value) } else { None }"
        prefix, rest = src.split("    if p2.flag")
        _, suffix = rest.split("    return None")
        for text in (
            src.replace("a2", "FALLBACK"),
            src.replace("FALLBACK: i64", "FALLBACK"),
            prefix + "    " + branch + suffix,
            prefix + "    return " + branch + suffix,
        ):
            path.write_text(text)
            check(path, True, require_packet=True)

        # A later bad client must still be diagnosed after the first error.
        client = src[src.index("fn client"):src.index("pub fn main")]
        path.write_text(src.replace("pub fn main", client.replace("client", "second") + "pub fn main"))
        result = subprocess.run([COMPILER, "--check", path], capture_output=True,
                                timeout=60, text=True)
        log = result.stdout + result.stderr
        if result.returncode != 1 or re.findall(r"error\[E091\].*::(\w+) at", log) != ["client", "second"]:
            raise RuntimeError(log)
        cache_controls(path, panel)
    print("OP2 controls PASS")


if __name__ == "__main__":
    main()
