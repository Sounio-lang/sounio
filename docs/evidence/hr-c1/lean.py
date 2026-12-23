"""Run from frozen source root. Compile fresh copies including private lemma queries."""
import os
from pathlib import Path
import re
import subprocess
import tempfile

modules = """SCCore SCRev SCSpatialReproducibleFpga SCPersistentF32 SCServiceInformation
SCWordInformation SCInformationContract SCInformationInverse SCInformationAffine
SCInformationRecovery SCInformationPipeline SCInformationPacked SCInformationForward
SCInformationFrame""".split()
allowed = {"propext", "Classical.choice", "Quot.sound"}
base = Path("formal").resolve()
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "lean-toolchain").write_bytes((base / "lean-toolchain").read_bytes())
    print("module\tline\ttheorem\tdependencies")
    for module in modules:
        src = (base / (module + ".lean")).read_text()
        names = [(i, m[1]) for i, line in enumerate(src.splitlines(), 1)
                 if (m := re.match(r"^(?:@\[[^]]*\] )?(?:private )?(?:theorem|lemma) (\S+)", line))]
        if module == "SCCore":
            names = []  # imported support only
        namespace, = re.findall(r"^namespace (\S+)", src, re.M)
        for _, name in names:
            src += f"\n#print axioms {namespace}.{name}\n"
        (root / (module + ".lean")).write_text(src)
        result = subprocess.run(["lean", "-o", module+".olean", module+".lean"], cwd=root,
                                env={**os.environ, "LEAN_PATH": tmp}, text=True, stdout=subprocess.PIPE)
        if result.returncode:
            raise SystemExit(result.stdout)
        reports = re.findall(r"^'([^']+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)$",
                             result.stdout, re.M)
        for (line, name), (decl, deps) in zip(names, reports, strict=True):
            deps = " ".join(deps.split())
            if not decl.endswith("."+name) or (deps and set(deps.split(", ")) - allowed):
                raise ValueError((name, decl, deps))
            print(module, line, name, deps or "none", sep="\t")
