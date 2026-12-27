"""Execute the seven recovery steps on Linux after rebuilding the compiler."""
from pathlib import Path
import os
import subprocess
import yaml

workflow = Path(".github/workflows/adr044-spatial-reproducible-fpga.yml")
steps = yaml.safe_load(workflow.read_text())["jobs"]["adr044-spatial-reproducible-fpga"]["steps"]
start, = [i for i,s in enumerate(steps) if s.get("name") == "ADR-044 and reversible batch parity"]
if len(steps[start:]) != 7 or not os.access(os.environ["MADAROS_RAW_BIN"], os.X_OK):
    raise ValueError("workflow or compiler changed")
for step in steps[start:]:
    print(step["name"], flush=True)
    subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], check=True)
print("HR_C6_CPU_STEPS_PASS")
