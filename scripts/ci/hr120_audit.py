"""Independent command oracle for U250 frame recovery, RTL and hardware."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
from xml.etree import ElementTree as ET

from hr107_route import routing, require

TOP = "recover_frame"
N = 16385
MASK = (1 << 64) - 1
GUARD = 0xbad0cafef00dcafe


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def commands():
    zero = (0,)*N
    yield 1, 0, zero, None
    for f, side in enumerate([17, MASK, 1 << 63]):
        if f == 0:
            states = [5 + ((i % 512) << 55) for i in range(N)]
        else:
            states = [(((i+f)*11400714819323198485) ^ (i//8)) & MASK for i in range(N)]
            states[:4] = [0, MASK, 2**63, 2**63-1]
        y = [(1536*s + 512*side + 7) & MASK for s in states]
        yield 0, side, tuple(states), tuple(y)
        if f == 0:
            require(len(set(states)) == 512 and len(set(y)) == 1, "collision cohort")
            yield 0, 0, zero, None
            yield 9, 0, zero, None
        if f == 2:
            y[12] = (y[12] + 1536) & MASK
            states[12] += 1
        yield 1, side, tuple(y), tuple(states)
    yield 1, 0, zero, None


def stream(path, n):
    data = path.read_bytes()
    require(data.endswith(bytes.fromhex("5a5aa5a50f0ff0f0")), "missing Vitis trailer")
    for row in struct.iter_unpack(f">{n+1}Q", data[:-8]):
        require(row[0] == n, "Vitis length")
        yield row[1:]


def scalar(path):
    for i, (idx, value) in enumerate(re.findall(r'\[\[transaction\]\]\s+(\d+)\s+0x(\w+)', path.read_text())):
        require(i == int(idx), "command order")
        yield int(value, 16)


def hls(root, cpp):
    require((root/"hls.exit").read_text().strip() == "0", "HLS failed")
    scripts = Path(__file__).parent/"hr120"
    inputs = {p.name: digest(p) for p in sorted(scripts.iterdir()) if p.suffix in (".cpp", ".sh", ".tcl")}
    inputs[TOP+".cpp"] = digest(cpp)
    require(inputs == {l.split()[1]: l.split()[0] for l in (root/"input.sha256").read_text().splitlines()},
            "HLS manifest")
    for filename, sha in inputs.items():
        require(digest(root/filename) == sha, filename)
    solution = root/f"prj_{TOP}/solution1"
    syn = solution/"syn/report"
    sim = solution/"sim"
    log = (root/"hls.log").read_text()
    for token in ("HR120_PASS frames=3 commands=10", "CSim done with 0 errors",
                  "C/RTL co-simulation finished: PASS"):
        require(token in log, token)
    top = ET.parse(syn/f"{TOP}_csynth.xml")
    require(top.findtext(".//Version") == "2025.1" and top.findtext(".//Part") == "xcu250-figd2104-2L-e"
            and float(top.findtext(".//TargetClockPeriod")) == 4, "target")
    loops = {}
    for loop in ("WRITE_RECORDS", "READ_RECORDS"):
        node = ET.parse(syn/f"{TOP}_Pipeline_{loop}_csynth.xml").find(f".//SummaryOfLoopLatency/{loop}")
        require(int(node.findtext("TripCount")) == N and node.findtext("PipelineII") == "1", loop)
        loops[loop] = dict(ii=1, depth=int(node.findtext("PipelineDepth")))
    rpt = (syn/f"{TOP}_csynth.rpt").read_text()
    for name, size in [("even", 1153), ("odd", 1152)]:
        line = next(l for l in rpt.splitlines() if f"|{name}_U " in l)
        fields = [s.strip() for s in line.split("|")[1:-1]]
        require("RAM_1P_URAM" in fields[1] and fields[5:8] == ["1", str(size), "64"], line)
    report = (sim/f"report/{TOP}_cosim.rpt").read_text()
    require("Simulation tool   : xsim" in report and re.search(r"Verilog\s*\|\s*Pass", report), "XSIM")
    tv = sim/"tv"
    c = tv/"cdatafile"
    rtl = tv/f"rtldatafile/rtl.{TOP}.autotvout_gmem1.dat"
    require(digest(rtl) == digest(c/f"c.{TOP}.autotvout_gmem1.dat"), "C vs RTL")
    records = zip(commands(), scalar(c/f"c.{TOP}.autotvin_op.dat"), scalar(c/f"c.{TOP}.autotvin_side.dat"),
                  stream(c/f"c.{TOP}.autotvin_gmem0.dat", N),
                  stream(c/f"c.{TOP}.autotvin_gmem1.dat", N+1), stream(rtl, N+1), strict=True)
    for i, ((op, side, src, expected), cmd, x, actual, before, after) in enumerate(records):
        require((cmd,x,actual) == (op,side,src), f"input {i}")
        data = before[:-1] if expected is None else expected
        require(after == data+(int(expected is None),), f"output {i}")
    rows = (sim/"report/verilog/result.transaction.rpt").read_text().splitlines()[1:]
    latency, intervals = [], []
    for i, row in enumerate(rows):
        prefix, idx, cycles, interval = row.split()
        require(prefix == "transaction" and idx == f"{i}:", "latency order")
        latency.append(int(cycles))
        if i < 9:
            intervals.append(int(interval))
    total = sum(intervals)+latency[-1]
    require(len(rows) == 10 and f'$TOTAL_EXECUTE_TIME = "{total}"' in
            (sim/"report/verilog/lat.rpt").read_text(), "cycle count")
    return dict(inputs=inputs, loops=loops, cycles=total, latency=latency, intervals=intervals,
                resources={r.tag: int(r.text) for r in top.find(".//AreaEstimates/Resources")},
                estimated_ns=float(top.findtext(".//EstimatedClockPeriod")), rtl_sha256=digest(rtl))


def route(root, cpp):
    require(digest(cpp) == digest(root/f"{TOP}.cpp"), "kernel source changed")
    require((root/"link.exit").read_text().strip() == "0", "link failed")
    bit = digest(root/f"{TOP}.hw.xclbin")
    require((root/"bit.sha256").read_text().split() == [bit, TOP+".hw.xclbin"], "image hash")
    bd = root/"_x/link/vivado/vpl/prj/prj.srcs/my_rm/bd/ulp/ulp.bd"
    nets = json.loads(bd.read_text())["design"]["nets"]
    clock = "ss_ucs_aclk_kernel_00"
    require({TOP+"_1/ap_clk", "ss_ucs/aclk_kernel_00"} <= set(nets[clock]["ports"]), "CU clock")
    return dict(**routing(root, TOP), xclbin_sha256=bit, clock=clock, bd_sha256=digest(bd))


def board(path, log, route_info):
    lines = log.read_text().splitlines()
    image = route_info["uuid"]
    marker = f"HR120_PHYSICAL_PASS frames=3 commands=10 overwrite_readbacks=3 uuid={image}"
    require(lines.count(marker) == 1 and lines[-1] == "HR120_JOB_PASS", "XRT run")
    require(lines[-2].split() == [digest(path), "board.bin"], "XRT trace hash")
    identity, = [line.split() for line in lines if "/dev/dri/renderD" in line]
    job, node, bdf, _, uuid = identity
    require(uuid == image and bdf == "0000:d8:00.1", "device identity")
    require(re.search(r"DATA_CLK \(Data\)\s+: 250 MHz", log.read_text()), "XRT data clock")
    data = path.read_bytes()
    rows = struct.iter_unpack(f"<{N+2}Q", data)
    for i, ((_, _, _, expected), row) in enumerate(zip(commands(), rows, strict=True)):
        require(row[-1] == GUARD and row[N] == int(expected is None), f"guard/status {i}")
        payload = (GUARD,)*N if expected is None else expected
        require(row[:N] == payload, f"board mismatch {i}")
    return dict(board_sha256=digest(path), log_sha256=digest(log), job=int(job), node=node,
                bdf=bdf, data_mhz=250, commands=10, rejected=4, forward=3*N,
                exact_inverse=3*N-1, altered_inverse=1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("cpp", type=Path)
    cli.add_argument("--route", action="store_true")
    cli.add_argument("--board", type=Path)
    cli.add_argument("--log", type=Path)
    args = cli.parse_args()
    if bool(args.board) != bool(args.log):
        cli.error("--board and --log must be given together")
    result = dict(hls=hls(args.root, args.cpp))
    if args.route or args.board:
        result["route"] = route(args.root, args.cpp)
    if args.board:
        result["board"] = board(args.board, args.log, result["route"])
    print(json.dumps(result, indent=2))
