"""Prepare or audit the frozen HR10.5 top against the HR9 transaction sequence."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct

from hr101_replay import QUERY, REMOVE, RESET, snapshot

SHA = "e273ef224b32438c26d381c68130b434a19f0bff88121f53d4ef726beb187378"
OPS = ("INSERT", "REMOVE", "QUERY", "RESET")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def vectors():
    yield RESET, None
    yield QUERY, snapshot([])
    for words in (
        [0x7e800000, 1, 0xfe800000, 0x3f800000, 0x33800000, 1],
        [0x80000000, 0x80000000, 0, 1],
        [0x7f800000, 0x7f800000, 0xff800000, 0x7fc01234],
        [0x7f7fffff, 0x7f7fffff, 0xff7fffff],
        [0x7fa00001, 0x80000001],
    ):
        live = []
        for cmd in words + [REMOVE + x for x in reversed(words)]:
            if cmd < REMOVE:
                live.append(cmd)
            else:
                live.remove(cmd - REMOVE)
            yield cmd, None
            yield QUERY, snapshot(live)
            yield QUERY, snapshot(live)
        yield words[0], None
        yield RESET, None
        yield QUERY, snapshot([])


def bench():
    lines = ['#include <cstdint>', '#include <cstdio>',
             'extern "C" void hr9(int64_t, int64_t*);', 'int main(){',
             '    int64_t out[16]={};']
    for cmd, ref in vectors():
        lines.append(f'hr9({cmd}LL,out);')
        if ref is not None:
            lines.append('{const int64_t ref[16]={' + ','.join(map(str, ref)) + '};')
            lines.append('for(int j=0;j<16;j++) if(out[j]!=ref[j]) return 1;}')
    lines.append('puts("HR106_TEST_PASS");return 0;}')
    return '\n'.join(lines) + '\n'


def prepare(root, candidate, unroll):
    data = candidate.read_bytes()
    require(hashlib.sha256(data).hexdigest() == SHA, "wrong gen2 output")
    root.mkdir()
    (root / "hr9.cpp").write_bytes(data)
    (root / "hr9_tb.cpp").write_text(bench())
    config = Path(__file__).parent / "hr106"
    scripts = ("hr106.tcl", "run.sh")
    if unroll:
        config /= "unroll"
        scripts += ("replay.tcl", "replay.sh")
    for name in scripts:
        (root / name).write_bytes((config / name).read_bytes())
    names = ("hr9.cpp", "hr9_tb.cpp", *scripts)
    (root / "input.sha256").write_text(''.join(
        f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {name}\n" for name in names))


def audit(root):
    require(hashlib.sha256((root / "hr9.cpp").read_bytes()).hexdigest() == SHA, "kernel changed")
    require((root / "hr9_tb.cpp").read_text() == bench(), "testbench drift")
    unroll = (root / "replay.tcl").exists()
    config = Path(__file__).parent / "hr106"
    if unroll:
        config /= "unroll"
    for script in config.iterdir():
        if script.is_file():
            require((root / script.name).read_bytes() == script.read_bytes(), script.name)
    rtl = root / "rtl"
    log = (rtl / "hr106.log").read_text()
    require((rtl / "run.exit").read_text().strip() == "0", "Vitis failed")
    if unroll:
        require((rtl / "replay.exit").read_text().strip() == "0", "replay failed")
        require(log.count("Unrolling loop") >= 6, "expected full unroll")
        log += (rtl / "replay.log").read_text()
    for marker in ("HR106_TEST_PASS", "CSIM finish", "C/RTL co-simulation finished: PASS",
                   "Complete partitioning on dimension 1"):
        require(marker in log, marker)
    sim = rtl / "sim"
    rpt = (sim / "report/hr9_cosim.rpt").read_text()
    require("Simulation tool   : xsim" in rpt and re.search(r'Verilog\s*\|\s*Pass', rpt), "XSIM")
    tv = sim / "tv"
    data = (tv / "rtldatafile/rtl.hr9.autotvout_gmem1.dat").read_bytes()
    require(data == (tv / "cdatafile/c.hr9.autotvout_gmem1.dat").read_bytes(), "C vs RTL")
    require(data.endswith(bytes.fromhex("5a5aa5a50f0ff0f0")), "Vitis stream trailer")
    data = data[:-8]
    commands = re.findall(r'\[\[transaction\]\]\s+(\d+)\s+0x([0-9a-fA-F]+)',
                          (tv / "cdatafile/c.hr9.autotvin_event_r.dat").read_text())
    rows = (sim / "report/verilog/result.transaction.rpt").read_text().splitlines()[1:]
    hist = {op: Counter() for op in OPS}
    records = []
    last = [0] * 16
    # Vitis 2025.1 encodes one length followed by 16 big-endian signed words.
    for i, ((cmd, ref), event, row, record) in enumerate(zip(
            vectors(), commands, rows, struct.iter_unpack(">17q", data), strict=True)):
        require(int(event[0]) == i and int(event[1], 16) == cmd, f"event {i}")
        prefix, idx, cycles, interval = row.split()
        require(prefix == "transaction" and idx == f"{i}:", f"latency {i}")
        if ref is not None:
            last = ref
        require(record[0] == 16 and list(record[1:]) == last, f"snapshot {i}")
        op = OPS[cmd >> 32]
        hist[op][int(cycles)] += 1
        records.append([i, op, cmd, int(cycles), None if interval == 'x' else int(interval)])
    require([sum(h.values()) for h in hist.values()] == [24, 19, 82, 6], "transaction counts")
    stats = list(map(int, next(line for line in rpt.splitlines()
                               if "Verilog" in line).split("|")[3:-1]))
    intervals = [r[4] for r in records[:-1]]
    require(records[-1][4] is None and None not in intervals, "missing interval")
    for values, offset in (([r[3] for r in records], 0), (intervals, 3)):
        require((min(values), max(values)) == (stats[offset], stats[offset+2]), "XSIM range")
    require(f'$TOTAL_EXECUTE_TIME = "{stats[6]}"' in
            (sim / "report/verilog/lat.rpt").read_text(), "XSIM total")
    verilog = rtl / "syn/verilog"
    control = (verilog / "hr9_control_s_axi.v").read_text()
    for addr, name in (("10", "event_r"), ("14", "event_r"), ("1c", "out_r"), ("20", "out_r")):
        require(f"0x{addr} : Data signal of {name}" in control, "control map")
    slots = [int(x or 0) for file in verilog.glob("hr9*.v")
             for x in re.findall(r"^#0 (?:p_ZZ3hr9E5)?state(?:_(\d+))? = 64'd0;", file.read_text(), re.M)]
    require(sorted(slots) == [*range(9), *range(10, 15)], "state register layout")
    synth = (rtl / "syn/report/hr9_csynth.rpt").read_text()
    for token in ("xcu250-figd2104-2L-e", "ap_ctrl_chain", "m_axi_gmem1_WDATA", "s_axi_control_WDATA"):
        require(token in synth, token)
    for port, direction, bits in (("m_axi_gmem1", "out", 64), ("s_axi_control", "in", 32)):
        require(re.search(rf"{port}_WDATA\s*\|\s*{direction}\|\s*{bits}\|", synth), port)
    timing = re.search(r'\|ap_clk\s*\|\s*([\d.]+) ns\|\s*([\d.]+) ns', synth)
    require(timing and float(timing[1]) == 4, "clock target")
    resources = next(line for line in synth.splitlines() if line.startswith("|Total ")).split('|')[2:-1]
    return dict(sha256=SHA, profile="noauto33" if unroll else "default",
                cycles=stats[6], interval_range=[stats[3], stats[5]], state_slots=sorted(slots),
                transactions=records, latency=hist, estimated_ns=float(timing[2]),
                resources=dict(zip(("BRAM_18K", "DSP", "FF", "LUT", "URAM"), map(int, resources), strict=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prepare", type=Path, metavar="GEN2_CPP")
    parser.add_argument("--unroll", action="store_true", help="prepare the full-unroll experiment")
    args = parser.parse_args()
    if args.unroll and not args.prepare:
        parser.error("--unroll requires --prepare")
    if args.prepare:
        prepare(args.directory, args.prepare, args.unroll)
    else:
        print(json.dumps(audit(args.directory), indent=2))
