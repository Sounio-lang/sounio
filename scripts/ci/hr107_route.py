"""Check the routed HR10.7 build before scheduling the physical replay."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import uuid

from hr106_hls import SHA

CLOCK = "clk_kernel_00_unbuffered_net"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def routing(root, top="hr9"):
    summary = (root / "summary.rpt").read_text()
    require("All user specified timing constraints are met." in summary, "global timing")
    lines = [line.split() for line in summary.splitlines() if line.startswith(CLOCK + " ")]
    require([CLOCK, "{0.000", "2.000}", "4.000", "250.000"] in lines, "kernel clock")
    [domain] = [row for row in lines if len(row) == 13 and row[1] != "{0.000"]
    for i in (1, 5, 9):
        require(float(domain[i]) >= 0 and int(domain[i+2]) == 0 and int(domain[i+3]) > 0,
                "kernel timing")
    for report, i in (("kernel", 1), ("hold", 5)):
        detail = (root / (report + ".rpt")).read_text()
        match = re.search(r"Slack \(MET\)\s*:\s*([\d.]+)ns", detail)
        require(CLOCK in detail and match and float(match[1]) == float(domain[i]), report)
    util = (root / "_x/reports/link/imp/impl_1_kernel_util_routed.rpt").read_text()
    require("Design State : Routed" in util, "utilization stage")
    [row] = [line for line in util.splitlines() if re.match(rf"\|\s+{re.escape(top)}_1\s+\|", line)]
    resources = dict(zip(("LUT", "LUTAsMem", "FF", "BRAM", "URAM", "DSP"),
                         map(int, re.findall(r"(\d+)\s+\[", row)), strict=True))
    info = (root / f"{top}.info").read_text()
    require(re.findall(r"^Instance:\s+(\S+)", info, re.M) == [top + "_1"], "CU count")
    require(re.search(r"Name:\s+ss_ucs_aclk_kernel_00\s+Type:\s+SCALABLE\s+"
                      r"Default Freq:\s+\d+ MHz\s+Requested Freq:\s+250 MHz\s+"
                      r"Achieved Freq:\s+250 MHz", info), "image frequency")
    image = str(uuid.UUID(re.search(r"UUID \(xclbin\):\s+(\S+)", info)[1]))
    return dict(uuid=image, period_ns=4, setup_ns=float(domain[1]), hold_ns=float(domain[5]),
                resources=resources)


def audit(root):
    require(hashlib.sha256((root / "hr9.cpp").read_bytes()).hexdigest() == SHA, "gen2")
    require((root / "link.exit").read_text().strip() == "0", "link")
    bit = hashlib.sha256((root / "hr9.hw.xclbin").read_bytes()).hexdigest()
    require((root / "bit.sha256").read_text().split() == [bit, "hr9.hw.xclbin"], "image hash")
    return dict(gen2_cpp=SHA, xclbin_sha256=bit, **routing(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    print(json.dumps(audit(parser.parse_args().build), indent=2))
