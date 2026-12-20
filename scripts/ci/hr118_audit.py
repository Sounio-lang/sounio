"""Check the HR11.8 reference experiment, including independent RTL payload replay."""
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
from xml.etree import ElementTree as ET

N = 16387


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_payload(data, n=N, width=5):
    stream = bytearray()
    for k in range(3):
        stream.extend(struct.pack(">Q", n))
        for i in range(n):
            value = (-1, 0, (i * 0x9e3779b97f4a7c15) ^ (i >> 3))[k]
            stream.extend(struct.pack(">Q", value % (1 << width)))
    stream.extend(bytes.fromhex("5a5aa5a50f0ff0f0"))
    require(stream == data, "unexpected RTL payload or framing")


def audit_variant(root, name, n=N, width=5):
    log = (root/f"{name}.log").read_text()
    for token in (f"HR118_PASS frames=3 records={n}", "CSim done with 0 errors",
                  "C/RTL co-simulation finished: PASS"):
        require(token in log, token)
    solution = root/f"prj_{name}/solution1"
    syn = solution/"syn/report"
    sim = solution/"sim"
    top = ET.parse(syn/"records_csynth.xml")
    require(top.findtext(".//Version") == "2025.1" and
            top.findtext(".//Part") == "xcu250-figd2104-2L-e" and
            float(top.findtext(".//TargetClockPeriod")) == 4, "target")
    report = (syn/"records_csynth.rpt").read_text()
    mode, ram = name.split("_")
    words = (n * width + 63) // 64
    banks = {"even": (words + 1)//2, "odd": words//2} if mode == "packed" else {"words": n}
    memories = {}
    for bank, depth in banks.items():
        row = next(r for r in report.splitlines() if f"|{bank}_U " in r)
        fields = [col.strip() for col in row.split("|")[1:-1]]
        require(f"RAM_1P_{ram.upper()}" in fields[1] and int(fields[6]) == depth,
                f"{name} storage binding")
        memories[bank] = dict(depth=depth, width=int(fields[7]))
        require(int(fields[7]) == (64 if mode == "packed" else width), "inferred width")
    loops = {}
    for loop in ("WRITE_RECORDS", "READ_RECORDS"):
        tree = ET.parse(syn/f"records_Pipeline_{loop}_csynth.xml")
        node = tree.find(f".//SummaryOfLoopLatency/{loop}")
        require(node is not None and int(node.findtext("TripCount")) == n, loop)
        loops[loop] = {k: int(node.findtext(k)) for k in ("PipelineII", "PipelineDepth")}
        require(loops[loop]["PipelineII"] == 1, f"{name} {loop} II")
    rpt = (sim/"report/records_cosim.rpt").read_text()
    require("Simulation tool   : xsim" in rpt and re.search(r"Verilog\s*\|\s*Pass", rpt), "XSIM")
    stats = [int(v) for v in next(r for r in rpt.splitlines() if "Verilog" in r).split("|")[3:-1]]
    rows = (sim/"report/verilog/result.transaction.rpt").read_text().splitlines()[1:]
    latencies, intervals = [], []
    for i, row in enumerate(rows):
        kind, number, latency, interval = row.split()
        require(kind == "transaction" and number == f"{i}:", "frame order")
        latencies.append(int(latency))
        if i < 2:
            intervals.append(int(interval))
    cycles = sum(intervals) + latencies[-1]
    require(len(rows) == 3 and stats[-1] == cycles and
            f'$TOTAL_EXECUTE_TIME = "{cycles}"' in (sim/"report/verilog/lat.rpt").read_text(),
            "transaction cycles")
    rtl = (sim/"tv/rtldatafile/rtl.records.autotvout_gmem1.dat").read_bytes()
    require(rtl == (sim/"tv/cdatafile/c.records.autotvout_gmem1.dat").read_bytes(), "C vs RTL")
    check_payload(rtl, n, width)
    return dict(memories=memories, resources={r.tag: int(r.text) for r in top.find(".//AreaEstimates/Resources")},
                estimated_ns=float(top.findtext(".//EstimatedClockPeriod")), loops=loops,
                latency=latencies, intervals=intervals, cycles=cycles,
                simulated_Mps_at_250MHz=round(3*n*250/cycles, 4),
                rtl_sha256=hashlib.sha256(rtl).hexdigest())


def mapped(raw, name):
    util = (raw/f"{name}_util.rpt").read_text()
    for token in ("Vivado v.2025.1", "xcu250-figd2104-2L-e", "Design State : Synthesized"):
        require(token in util, token)
    hierarchy = (raw/f"{name}_hier.rpt").read_text()
    row = next(r for r in hierarchy.splitlines() if r.startswith("| records ") and "(top)" in r)
    names = ("LUT", "LogicLUT", "LUTRAM", "SRL", "FF", "RAMB36E2", "RAMB18E2", "URAM288", "DSP48E2")
    usage = dict(zip(names, map(int, row.split("|")[3:-1]), strict=True))
    counts = dict(r.split() for r in (raw/f"{name}.counts").read_text().splitlines())
    for prim in names[-4:]:
        require(usage[prim] == int(counts[prim]), f"{name} {prim} mismatch")
    return usage


def mapping(raw, runs):
    require((raw/"map.exit").read_text().strip() == "0", "Vivado exit")
    log = (raw/"mapping.log").read_text()
    require("ERROR:" not in log and log.count("synth_design completed successfully") == 4,
            "incomplete mapping")
    expected = {line.split()[1]: line.split()[0] for line in (raw/"mapping.sha256").read_text().splitlines()}
    paths = [raw/"map.sh", raw/"map.tcl"]
    for name, result in runs.items():
        verilog = raw/f"prj_{name}/solution1/syn/verilog"
        require((verilog/"records.v").is_file(), "missing records RTL")
        paths.extend(verilog.glob("*.v"))
        result["vivado_ooc"] = mapped(raw, name)
    require(expected == {str(p.relative_to(raw)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in paths}, "mapping manifest")


def audit(reference, raw, n=N, width=5):
    require((raw/"run.exit").read_text().strip() == "0", "Vitis exit")
    hashes = {}
    for path in sorted(reference.iterdir()):
        data = path.read_bytes()
        require(data == (raw/path.name).read_bytes(), path.name)
        if path.name not in ("input.sha256", "map.sh", "map.tcl"):
            hashes[path.name] = hashlib.sha256(data).hexdigest()
    manifest = {line.split()[1]: line.split()[0] for line in (raw/"input.sha256").read_text().splitlines()}
    require(manifest == hashes, "input manifest")
    runs = {f"{mode}_{ram}": audit_variant(raw, f"{mode}_{ram}", n, width)
            for mode in ("packed", "dense") for ram in ("bram", "uram")}
    mapping(raw, runs)
    return dict(inputs=hashes, mapping_manifest_sha256=hashlib.sha256(
        (raw/"mapping.sha256").read_bytes()).hexdigest(), variants=runs)


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), indent=2))
