"""Pass decimal streams to Lean. No Sounio parser or AST reconstruction here."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

PANEL = Path(__file__).resolve().parent / "panel"


def record(log, tag, limit):
    lines = [line for line in log.splitlines() if line.startswith(tag)]
    if len(lines) != 1 or not re.fullmatch(tag + r"(?: [0-9]{1,19})+", lines[0]):
        raise ValueError(f"expected exactly one complete {tag} record")
    values = [int(n) for n in lines[0].split()[1:]]
    if len(values) > limit:
        raise ValueError(f"oversized {tag}")
    return values


def capture(path):
    # The reference projection always comes from the source under test.
    # Obtain the claimed packet and verdict again via the original interface.
    source = Path(path).read_bytes()
    runs = []
    for flag in ("--emit-op2-ast", "--emit-e426-returns"):
        run = subprocess.run([os.environ["SOUC_BIN"], "--check", path, flag],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=60)
        log = run.stdout
        errors = re.findall(r"^error\[([^]]+)\]", log, re.M)
        bad = run.returncode == 1
        if (run.returncode not in (0, 1) or errors != (["E091"] if bad else [])
                or ("check: OK" in log) != (not bad)
                or bad and "through an optional result" not in log
                or Path(path).read_bytes() != source):
            raise RuntimeError(f"inconsistent check of {path}\n{log}")
        runs.append((record(log, "E426OP2", 4096), bad))
        if flag == "--emit-op2-ast":
            raw = record(log, "E426AST", 16384)
        elif "E426AST" in log:
            raise ValueError("unexpected projection on packet-only route")
    if runs[0] != runs[1]:
        raise ValueError(f"packet or verdict changed between checks of {path}")
    packet, bad = runs[1]
    return raw, packet, str(bad).lower(), hashlib.sha256(source).hexdigest()


def unit(key, data):
    raw, packet, bad, digest = data
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", key):
        raise ValueError("invalid unit identifier")
    yield f"-- source SHA-256 {digest}"
    yield f"def ast_{key} : OP.Wire := {raw}"
    yield f"def pkt_{key} : OP.Wire := {packet}"
    yield f"theorem ok_{key} : Live.verify ast_{key} pkt_{key} {bad} = true := by decide +kernel"
    yield f"theorem present_{key} : (Live.decode ast_{key}).isSome := by decide +kernel"
    yield f"def u_{key} : MO.UnitAST := ((Live.decode ast_{key}).get present_{key}).unit"
    result = f"∃ w, Objects.escapes u_{key} w"
    proof = f"(Live.verdict ok_{key} present_{key})"
    if bad == "true":
        yield f"theorem verdict_{key} : {result} := {proof}.mp rfl"
    else:
        yield f"theorem verdict_{key} : ¬ ({result}) := fun h => Bool.noConfusion ({proof}.mpr h)"
    yield f"#print axioms ok_{key}"
    yield f"#print axioms verdict_{key}"


def generate(directory, source=None):
    rows = {"input": capture(source)} if source is not None else {
        p.stem: capture(p) for p in sorted(PANEL.glob("*.sio"))
    }
    lines = ["import Live", "set_option maxRecDepth 32768", "set_option maxHeartbeats 16000000"]
    for key, data in rows.items():
        lines.extend(unit(key, data))
    if source is None:
        if (len(rows), len({v[3] for v in rows.values()}),
                sum(v[2] == "true" for v in rows.values())) != (55, 50, 11):
            raise ValueError("incomplete panel")
        # Move both IDs, change spellings and spans, keep the escape.
        probe = directory / "shift.sio"
        probe.write_text("fn prior() -> i64 { 3 }\n" +
                         (PANEL / "c24.sio").read_text().replace("choose", "pick_field"))
        shifted = capture(probe)
        if shifted[1][0] == rows["c24"][1][0] or shifted[2] != "true":
            raise ValueError("signature shift did not take effect")
        lines.extend(unit("shift", shifted))
        # Only the resolved argument changes between c24 and c54. Neither
        # an otherwise valid packet nor its verdict may be transplanted.
        for expr in (
            "ast_c24 pkt_c54 false", "ast_c54 pkt_c24 true",
            "ast_c24 pkt_c24 false", "ast_c24 pkt_c24.dropLast true",
            "ast_c24.dropLast pkt_c24 true", "(ast_c24 ++ [0]) pkt_c24 true",
            "(ast_c24.set 2 999) pkt_c24 true", "ast_shift pkt_c24 true",
            "(ast_c24.set 0 2) pkt_c24 true", "(ast_c24.set 1 99) pkt_c24 true",
        ):
            lines.append(f"example : Live.verify {expr} = false := by decide +kernel")
    (directory / "LiveUnits.lean").write_text("\n".join(lines) + "\n")
    print(f"OP2_CAPTURE units={len(rows)} distinct={len({v[3] for v in rows.values()})}")


if __name__ == "__main__":
    generate(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) == 3 else None)
