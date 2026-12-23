"""Reconstruct the HR10.8 receipt from the two archived runs and fresh emissions."""
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import hr106_hls
import hr107_physical
import hr107_route

require = hr106_hls.require
KEY = "9c426c1c12c66b24508ca9a05cf30da1dbcc8a3a53f927db5f301563b41d9aae"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt(archives, work):
    rtl, board = archives / "hr10.6", archives / "hr10.7"
    build, test = board / "build", board / "test"
    for directory in (rtl, board):
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=directory, check=True)
    boot = Path(f"docs/evidence/gen2-fixpoint/{KEY}.receipt")
    fields = dict(line.split("=", 1) for line in boot.read_text().splitlines())
    require(fields["gen2_sha256"] == fields["gen3_sha256"], "bootstrap mismatch")
    cpp = (work / "accumulator.cpp").read_bytes()
    require(cpp == (build / "hr9.cpp").read_bytes() == (rtl / "hr9.cpp").read_bytes(), "C++ drift")
    with ZipFile(build / "hr9.hw.xo") as xo:
        require(xo.read("hr9/cpu_sources/hr9.cpp") == cpp, "XO source mismatch")
    for name in ("link.sh", "constrain.tcl", "report.tcl"):
        require(digest(Path("scripts/ci/hr107") / name) == digest(build / name), name)
    for name in ("f32_session.hpp", "f32_xrt.hpp"):
        require(digest(Path("tools/fpga") / name) == digest(test / name), name)
    require(digest(Path("tests/hardware/hr107_session.cpp")) == digest(test / "session.cpp"), "client")
    sim = hr106_hls.audit(rtl)
    require(json.loads(json.dumps(sim)) == json.loads((rtl / "audit.json").read_text()), "RTL audit")
    route = hr107_route.audit(build)
    metrics = hr107_physical.verify(board)
    require(route == json.loads((board / "route.json").read_text()), "routing")
    require(json.loads(json.dumps(metrics)) == json.loads((board / "metrics.json").read_text()), "physical metrics")
    job = (board / "final-job").read_text().strip()
    paths = [
        "hr10.6/SHA256SUMS", "hr10.6/hr9_tb.cpp", "hr10.6/audit.json",
        "hr10.6/rtl/sim/report/hr9_cosim.rpt", "hr10.6/rtl/syn/report/hr9_csynth.rpt",
        "hr10.7/SHA256SUMS", "hr10.7/jobs.txt", "hr10.7/metrics.json",
        "hr10.7/build/_x/reports/link/imp/impl_1_kernel_util_routed.rpt",
        *("hr10.7/build/" + x for x in ("hr9.hw.xo", "level0_wrapper_routed.dcp", "summary.rpt",
          "hr9.info", "clocks.rpt", "kernel.rpt", "hold.rpt", "link.log", "input.sha256")),
        *("hr10.7/test/" + x for x in ("device.sha256", "cases.jsonl.gz", "session.cpp", "session",
          "physical.sbatch", "xrt_host.py", "run.py", "oracle.py", "bench.py", "host.jsonl",
          "fpga.jsonl", "host-bench.jsonl", "fpga-bench.jsonl", f"u250-{job}.log")),
    ]
    sources = ["examples/fpga/hr102_accumulator.sio", "examples/fpga/hr102_counter.sio",
               "examples/fpga/hr108_leave_one_out.sio",
               "self-hosted/check/check.sio", "self-hosted/compiler/codegen/hardware/persistent.sio",
               "bin/souc", "tools/fpga/f32_session.hpp", "tools/fpga/f32_xrt.hpp",
               "formal/SCPersistentF32.lean", "tests/hardware/hr108_information.cpp"]
    # Record the observable plan fields. Madaros consumes the internal AST in memory.
    header = re.match(rb"// Sounio persistent v1 fpga-u250 clock_mhz=(\d+) decl=(\d+)\.\.(\d+)\n"
                      rb"// module (\d+) hash131=(\d+)\n", cpp)
    require(header, "plan origin")
    clock, start, end, owner, fingerprint = map(int, header.groups())
    h = 17
    for byte in Path("examples/fpga/hr102_accumulator.sio").read_bytes():
        h = (h * 131 + byte + 256) % 2147483647
    require(h == fingerprint, "source fingerprint")
    [state] = re.findall(rb"static int64_t state\[(\d+)\]", cpp)
    [depth] = re.findall(rb"m_axi port=out .* depth=(\d+)", cpp)
    [args] = re.findall(rb"static void sio_step\(([^)]+)\)", cpp)
    return dict(schema="hr10.8/v1", bootstrap=fields, bootstrap_sha256=digest(boot),
                stdlib_tree=subprocess.check_output(["git", "rev-parse", "HEAD:stdlib"], text=True).strip(),
                source_sha256={x: digest(Path(x)) for x in sources},
                plan_from_emission=dict(owner=owner, span=[start, end], module_hash131=fingerprint,
                                        arity=len(args.split(b",")), state_len=int(state),
                                        output_len=int(depth), clock_mhz=clock),
                counter_cpp_sha256=digest(work / "counter.cpp"), routed=route,
                rtl_transactions=len(sim["transactions"]), rtl_cycles=sim["cycles"],
                physical_job=job, replay=metrics["replay"], bench_queries=metrics["bench_queries"],
                archive_sha256={x: digest(archives / x) for x in paths})


if __name__ == "__main__":
    print(json.dumps(receipt(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
