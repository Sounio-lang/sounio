import csv
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

assert __debug__
base = Path("../multioption")
obj = Path("../objects")
with (obj / "table.tsv").open(newline="") as source:
    table = list(csv.DictReader(source, delimiter="\t"))
with (obj / "matrices.tsv").open(newline="") as source:
    mat = {k: json.loads(v) for k, v in csv.reader(source, delimiter="\t")}
units = json.loads((base / "labels.json").read_text())


def parts(k):
    src = (base / "panel" / f"{k}.sio").read_text()
    fields = re.findall(r"(\w+): i64", src.split("struct Boxed { ")[1].split(" }")[0])
    n = len(re.findall(r"a\d+: &Boxed", src))
    return src, fields, n


def cases():
    for k, y in sorted(units.items()):
        src, f, n = parts(k)
        guards = [
            (max(1, y["actual"][g[0] - 1]) - 1, f.index(g[1])) if g else None
            for g, _ in y["arms"]
        ]
        assert guards[-1] is None and all(guards[:-1])

        def case(group, m, alias=False):
            assert len(m) == n and all(len(r) == len(f) for r in m)
            assert not alias or m[0] == m[1]
            j = next(j for j, g in enumerate(guards) if g is None or m[g[0]][g[1]] == 0)
            root, hit = y["expected"][j]
            assert hit
            target = y["arms"][j][1]
            field = target[1] if isinstance(target, list) else ""
            return dict(k=k, group=group, m=m, alias=alias, j=j, root=root, field=field)

        def ones():
            return [[1] * len(f) for _ in range(n)]

        if mat[k] is not None:
            r = case("matrix", mat[k])
            assert r["root"] == 0
            yield r
        for t in table:
            if t["unit"] == k and t["reachable"] == "true":
                m = ones()
                a, s = int(t["zero_arg"]), int(t["zero_field"])
                if a < n:
                    m[a][s] = 0
                r = case("arm", m)
                assert r["j"] == int(t["index"]) and r["root"] == int(t["root"])
                yield r
        coords = sorted(set(guards[:-1]))
        for bits in itertools.product([0, 1], repeat=len(coords)):
            m = ones()
            for (a, s), b in zip(coords, bits):
                m[a][s] = b
            yield case("cube", m)
        if k == "c24":
            for b, v in itertools.product([0, 1], repeat=2):
                yield case("alias", [[b, v], [b, v]], True)
                yield case("distinct", [[b, v], [b, v]])


globals_ = ["FALLBACK", "SECONDARY", "THIRD", "FOURTH"]


def emit(r):
    k, m, j, root, alias, field = [
        r[a] for a in ("k", "m", "j", "root", "alias", "field")
    ]
    src, f, n = parts(k)
    decl, body = src.split("fn choose(")
    sel, client = body.split("fn client(")
    prefix, call = client.split("return choose(")
    args = call.split(")")[0]
    tag = iter(range(33))
    tagged = re.sub(
        r"return (Some\(&[\w.]+\)|None)",
        lambda z: "return " + str(next(tag)),
        sel.replace("Option<&i64>", "i64"),
    )
    s = (
        decl
        + "fn choose("
        + sel
        + "fn identify("
        + tagged
        + "fn client("
        + prefix.replace("Option<&i64>", "i64")
    )
    s += f"let got = choose({args})\n    let tag = identify({args})\n"
    if k == "c24":
        s += f"    if (a1 as i64) {'!=' if alias else '=='} (a2 as i64) {{ return 110 }}\n"
    if root != -1:
        target = (
            globals_[-root - 2]
            if root < 0
            else ("tmp" if root == 0 else f"a{root}") + "." + field
        )
        s += f"    let ptr = &{target}\n"
        some = "if (v as i64) == (ptr as i64) { return 40 + tag } return 80 + tag"
        none = "return 90 + tag"
    else:
        some, none = "return 80 + tag", "return 40 + tag"
    s += (
        "    match got {\n        Some(v) => { "
        + some
        + " }\n        None => { "
        + none
        + " }\n    }\n    return 111\n}\npub fn main() -> i64 {\n"
    )
    for i, row in enumerate(m[:1] if alias else m):
        s += (
            f"    let x{i} = Boxed {{ "
            + ", ".join(f"{a}: {b}" for a, b in zip(f, row))
            + " }\n"
        )
    return (
        s
        + "    return client("
        + ", ".join("&x" + str(0 if alias else i) for i in range(n))
        + ")\n}\n"
    )


def lean(rows):
    yield "import LiveUnits\nimport Witness\nimport Reach\nopen Objects\nset_option maxRecDepth 16384\nset_option maxHeartbeats 8000000"
    for i, r in enumerate(rows):
        u = "u_" + r["k"]
        j = r["j"]
        a = r["root"]
        base = ".frame" if not a else f"(.external {0 if r['alias'] else a - 1})"
        p = (
            ".absent"
            if a == -1
            else ".global " + str(list(globals_[-a - 2].encode()))
            if a < 0
            else f".member {base} " + str(list(r["field"].encode()))
        )
        m = str(r["m"]).replace("[", "#[")
        w = f"world{i}"
        addr = "(fun _ => 0)" if r["alias"] else "id"
        yield f"def {w} : World := ⟨{addr}, (unpack {m}).heap⟩"
        proof = "⟨rfl," * j + "rfl" + "⟩" * j
        yield f"theorem trial{i} : fires {u} {w} {u}.arms {j} ∧ execute {u} {w} = some (({u}.arms[{j}]'(by decide)), {p}) := ⟨{proof},rfl⟩"
        yield f"#print axioms trial{i}"


if __name__ == "__main__":
    d = Path(sys.argv[1])
    rows = list(cases())
    for r in rows:
        r["sha"] = hashlib.sha256(emit(r).encode()).hexdigest()
    (d / "cases.json").write_text(json.dumps(rows, sort_keys=True) + "\n")
    (d / "Trials.lean").write_text("\n".join(lean(rows)) + "\n")
    print(len(rows))
