"""Render checked Madaros trees as closed Lean obligations. No source parsing."""
import argparse
import hashlib
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
OPS = {"^": "xor", "&": "band", "|": "bor"}


def term(tokens, depth=0):
    if not tokens or depth > 32:
        raise ValueError("incomplete or too deep expression")
    token = tokens.pop()
    if token in OPS:
        return f"(.{OPS[token]} {term(tokens, depth+1)} {term(tokens, depth+1)})"
    if token in ("s", "x"):
        return ".state" if token == "s" else ".side"
    return f"(.lit {word(token)})"


def affine_term(tokens, depth=0):
    """Return a Lean term and its literal value, if syntactically a literal."""
    if not tokens or depth > 32:
        raise ValueError("incomplete or too deep affine expression")
    token = tokens.pop()
    if token in ("+", "-", "*"):
        l, a = affine_term(tokens, depth + 1)
        r, b = affine_term(tokens, depth + 1)
        if token == "*":
            if a is not None:
                return f"(.left {a} {r})", None
            if b is not None:
                return f"(.right {l} {b})", None
            raise ValueError("nonliteral affine factor")
        op = "add" if token == "+" else "sub"
        return f"(.{op} {l} {r})", None
    if token in ("s", "x"):
        return (".state" if token == "s" else ".side"), None
    value = word(token)
    return f"(.lit {value})", value


def word(token):
    if re.fullmatch(r"-?[0-9]{1,19}", token) and -(1 << 63) <= int(token) < 1 << 63:
        return int(token) % (1 << 64)
    raise ValueError(f"invalid word {token!r}")


def recovery_tree(tokens, depth=0):
    if not tokens or depth > 32:
        raise ValueError("missing or too deep recovery tree")
    token = tokens.pop()
    if token in ("s", "x", "t"):
        return {"s": ".arg", "x": ".side", "t": ".tag"}[token]
    if token in ("+", "-", "*", ">"):
        left = recovery_tree(tokens, depth + 1)
        if token == ">":
            if not tokens or not 0 <= word(tokens[-1]) < 64:
                raise ValueError("invalid logical shift")
            return f"(.shr {left} {word(tokens.pop())})"
        right = recovery_tree(tokens, depth + 1)
        op = {"+": "add", "-": "sub", "*": "mul"}[token]
        return f"(.{op} {left} {right})"
    return f"(.lit {word(token)})"


def recovery_proof(i, record):
    kind, source, save, target, mode, width, *tokens = record.split()
    if not all(name.isidentifier() for name in (source, save, target)) or mode not in ("1", "2"):
        raise ValueError("invalid recovery header")
    d = word(width)
    if d > 64:
        raise ValueError("invalid loss width")
    tokens.reverse()
    pipeline = kind == "SIO_PIPELINE_V1"
    names = []
    if pipeline:
        if not tokens or not 1 <= word(tokens[-1]) <= 64:
            raise ValueError("invalid stage count")
        stages = []
        for _ in range(word(tokens.pop())):
            if not tokens or not tokens[-1].isidentifier():
                raise ValueError("missing stage name")
            names.append(tokens.pop())
            stages.append(affine_term(tokens)[0])
        forward = "[" + ", ".join(stages) + "]"
    else:
        forward = affine_term(tokens)[0]
    if not tokens or tokens.pop() != "=":
        raise ValueError("missing record")
    saved = recovery_tree(tokens)
    if not tokens or tokens.pop() != "=":
        raise ValueError("missing decoder")
    k = 0
    if d != 64:
        # Read k from the emitted product. Lean checks both k*a and the
        # entire decoder, including the exact shift and high-bit weight.
        prefix = ["*"] if d == 0 else ["+", ">", "*"]
        n = len(prefix)
        if len(tokens) <= n or tokens[-n:][::-1] != prefix:
            raise ValueError("missing reconstruction product")
        k = word(tokens[-n-1])
    decoded = recovery_tree(tokens)
    if tokens:
        raise ValueError("trailing recovery tokens")
    flag, side = ("true", "Or.inl rfl") if mode == "2" else ("false", "Or.inr rfl")
    header = ["", "section", "open Sounio.SCInformationRecovery"]
    ty, prop, proof = "Sounio.SCInformationAffine.Term", "Optimal", "certified"
    if pipeline:
        header.extend(["open Sounio.SCInformationPipeline", "-- stages " + " -> ".join(names)])
        ty, prop, proof = "List " + ty, "GlobalOptimal", "certified_pipeline"
    return header + [
            f"-- {source} -> {save}, {target} ({d} {'bit' if d == 1 else 'bits'})",
            f"def input{i} : {ty} := {forward}",
            f"def saved{i} : Tree := {saved}",
            f"def output{i} : Tree := {decoded}",
            f"theorem optimal{i} : {prop} input{i} saved{i} output{i} {d} {flag} :=",
            f"  {proof} input{i} saved{i} output{i} {d} {flag} {k} (by decide) rfl rfl ({side}) rfl rfl",
            f"#print axioms optimal{i}", "end"]


def pack_term(tokens, depth=0):
    if not tokens or depth > 16:
        raise ValueError("incomplete or too deep packing expression")
    t = tokens.pop()
    ops = {"&": "&&&", "|": "|||", "^": "^^^", "<": "<<<", ">": ">>>"}
    if t in ops:
        x = pack_term(tokens, depth + 1)
        y = pack_term(tokens, depth + 1)
        if t in ("<", ">"):
            y += ".toNat"
        return f"({x} {ops[t]} {y})"
    if t in ("__lo", "__hi", "__off", "__tag"):
        return t[2:]
    return f"({word(t)} : W)"


def pack_proof(i, record, prev):
    kind, source, writer, reader, width, *tokens = record.split()
    header = prev.split()
    if (header[0] not in ("SIO_RECOVERY_V1", "SIO_PIPELINE_V1") or
            header[1] != source or header[5] != width or writer == reader or
            not writer.isidentifier() or not reader.isidentifier()):
        raise ValueError("packing without matching recovery")
    d = word(width)
    tokens.reverse()
    lo = pack_term(tokens)
    if not tokens or tokens.pop() != "=":
        raise ValueError("missing high lane")
    hi = pack_term(tokens)
    if not tokens or tokens.pop() != "=":
        raise ValueError("missing reader")
    result = pack_term(tokens)
    if tokens or "tag" in result:
        raise ValueError("invalid reader")
    forward = (f"SCInformationPipeline.execute input{i} s x" if header[0] == "SIO_PIPELINE_V1"
               else f"SCInformationAffine.eval s x input{i}")
    side = "x" if header[4] == "2" else "z"
    return ["", "section", "open Sounio Sounio.SCInformationPacked",
            f"-- {source} -> {writer}, {reader}",
            f"def store{i} (lo hi off tag : W) : W × W := ({lo}, {hi})",
            f"def load{i} (lo hi off : W) : W := {result}",
            f"theorem writer{i} : store{i} = put {d} := rfl",
            f"theorem reader{i} : load{i} = SCInformationPacked.read {d} := rfl",
            f"theorem packed{i} (lo hi off s x z : W) :",
            f"    let p := store{i} lo hi off (SCInformationRecovery.run s 0 0 saved{i})",
            f"    SCInformationRecovery.run ({forward}) {side} (load{i} p.1 p.2 off) output{i} = s := by",
            f"  obtain ⟨fit, undo⟩ := optimal{i}.1 s x z",
            f"  dsimp only",
            f"  rw [writer{i}, reader{i}, recovery {d} (by decide) _ _ _ _ fit]",
            f"  exact undo", f"#print axioms packed{i}", "end"]


def render(log, digest):
    prefixes = ("SIO_INFO_V1 ", "SIO_AFFINE_V1 ", "SIO_RECOVERY_V1 ", "SIO_PIPELINE_V1 ", "SIO_PACK_V1 ")
    records = [line for line in log.splitlines() if line.startswith(prefixes)]
    if not records:
        raise ValueError("no inverse certificates in successful check")
    pipeline = any(r.startswith("SIO_PIPELINE_V1 ") for r in records)
    recovery = pipeline or any(r.startswith("SIO_RECOVERY_V1 ") for r in records)
    has_affine = recovery or any(r.startswith("SIO_AFFINE_V1 ") for r in records)
    lines = ["import SCInformationInverse"]
    if any(r.startswith("SIO_PACK_V1 ") for r in records):
        lines.append("import SCInformationPacked")
    if has_affine:
        lines.append("import SCInformationAffine")
        if recovery:
            lines.append("import SCInformationRecovery")
            if pipeline:
                lines.append("import SCInformationPipeline")
                lines.append("set_option maxRecDepth 8192")
    else:
        lines.append("open Sounio.SCInformationContract")
    lines.append(f"-- root source SHA-256 {digest}")
    i = -1
    for j, record in enumerate(records):
        if record.startswith("SIO_PACK_V1 "):
            if not j:
                raise ValueError("orphan packing certificate")
            lines.extend(pack_proof(i, record, records[j-1]))
            continue
        i += 1
        if record.startswith(("SIO_RECOVERY_V1 ", "SIO_PIPELINE_V1 ")):
            lines.extend(recovery_proof(i, record))
            continue
        kind, source, target, mode, *tokens = record.split()
        if not all(name.isidentifier() for name in (source, target)) or mode not in ("1", "2"):
            raise ValueError("invalid certificate header")
        tokens.reverse()
        affine = kind == "SIO_AFFINE_V1"
        if has_affine:
            ns = "SCInformationAffine" if affine else "SCInformationContract"
            lines.extend(["", "section", f"open Sounio.{ns}"])
        forward = affine_term(tokens)[0] if affine else term(tokens)
        if not tokens or tokens.pop() != "=":
            raise ValueError("missing inverse")
        if affine:
            if len(tokens) < 2 or tokens[-1] != "*":
                raise ValueError("expected inverse multiplier")
            multiplier = word(tokens[-2])
            backward = affine_term(tokens)[0]
        else:
            backward = term(tokens)
        if tokens:
            raise ValueError("trailing tokens")
        flag, proof = ("true", "certified_given") if mode == "2" else ("false", "certified_alone")
        args = "rfl rfl rfl" if mode == "2" else "rfl rfl rfl rfl"
        if affine:
            side = "Or.inl rfl" if mode == "2" else "Or.inr rfl"
            proof, args = "certified", f"{flag} {multiplier} rfl ({side}) rfl"
        lines.extend(["", f"-- {source} -> {target}",
                      f"def input{i} : Term := {forward}",
                      f"def output{i} : Term := {backward}",
                      f"theorem roundtrip{i} : Inverse input{i} output{i} {flag} :=",
                      f"  {proof} input{i} output{i} {args}",
                      f"#print axioms roundtrip{i}"])
        if has_affine:
            lines.append("end")
    return "\n".join(lines) + "\n", i + 1


def certify(compiler, source, output):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    env = dict(os.environ, SOUNIO_INFO_CERT="1")
    run = subprocess.run([compiler, "check", source], env=env, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    if run.returncode or "check: OK" not in run.stdout:
        raise ValueError(run.stdout)
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError("source changed during check")
    proof, n = render(run.stdout, digest)
    with TemporaryDirectory() as tmp:
        env = dict(os.environ, LEAN_PATH=tmp)
        modules = ["SCInformationContract", "SCInformationInverse"]
        if "import SCInformationAffine" in proof:
            modules.append("SCInformationAffine")
        if "import SCInformationRecovery" in proof:
            modules.append("SCInformationRecovery")
        if "import SCInformationPipeline" in proof:
            modules.append("SCInformationPipeline")
        if "import SCInformationPacked" in proof:
            modules.append("SCInformationPacked")
        for module in modules:
            subprocess.run(["lean", "-o", f"{tmp}/{module}.olean", f"{module}.lean"],
                           cwd=ROOT / "formal", env=env, check=True)
        candidate = Path(tmp, "Certificate.lean")
        candidate.write_text(proof)
        audit = subprocess.run(["lean", candidate], cwd=ROOT / "formal", env=env,
                               text=True, stdout=subprocess.PIPE)
        print(audit.stdout, end="")
        audit.check_returncode()
        if re.search("sorryAx|_native|Lean.ofReduceBool", audit.stdout):
            raise ValueError("untrusted proof dependency")
    with output.open("x") as f:
        f.write(proof)
    station = "HR114" if "import SCInformationAffine" in proof else "HR113"
    if "import SCInformationRecovery" in proof:
        station = "HR116" if "import SCInformationPipeline" in proof else "HR115"
        for line in proof.splitlines():
            if line.startswith("-- ") and line.endswith((" bit)", " bits)")):
                print(line[3:])
    if "import SCInformationPacked" in proof:
        station = "HR117"
    print(f"{station}_CERTIFIED inverses={n} source_sha256={digest}")
    return [line.split()[1:5] for line in run.stdout.splitlines() if line.startswith("SIO_PACK_V1 ")]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path, help="fresh Lean file")
    cli.add_argument("--compiler", default=os.environ.get("MADAROS_RAW_BIN"))
    args = cli.parse_args()
    if not args.compiler:
        cli.error("provide --compiler or MADAROS_RAW_BIN")
    certify(args.compiler, args.source, args.output)
