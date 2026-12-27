"""Validate an implemented four-CU image before sending it to a U250."""
from pathlib import Path
import json
import re
import sys
import uuid

from audit import TOPS, digest, require

CLOCK = 'clk_kernel_00_unbuffered_net'


def route(root, simulation):
    require((root/'link.exit').read_text().strip() == '0', 'link')
    bit = digest(root/'resident.hw.xclbin')
    require((root/'bit.sha256').read_text().split() == [bit, 'resident.hw.xclbin'], 'image')
    linked = {name:sha for sha, name in map(str.split, (root/'linked.sha256').read_text().splitlines())}
    for name in ('link.cfg','constrain.tcl','report.tcl'):
        require(digest(Path(__file__).with_name(name))==linked[name], name)
    require(set(simulation)==set(TOPS), 'kernel set')
    for top in TOPS:
        record = simulation[top]
        require(record['issue']['ii']==record['sample']['ii']==1, top+' pipeline')
        require(record['sample']['depth']==1, top+' polling interval')
        require(record['transactions']==[
            dict(rows=n,valid=valid,cycles=n,matched_words=n*int(top[2:4]))
            for n,valid in [(1024,1024),(67,66)]], top+' RTL cadence')
        for suffix, key in [('.cpp','source_sha256'), ('.xo','xo_sha256')]:
            require(linked[top+suffix] == simulation[top][key], top+' simulation mismatch')
    bd = root/'ulp.bd'
    if not bd.exists():
        bd = root/'_x/link/vivado/vpl/prj/prj.srcs/my_rm/bd/ulp/ulp.bd'
    nets = json.loads(bd.read_text())['design']['nets']
    pins = {top+'_1/ap_clk' for top in TOPS} | {'ss_ucs/aclk_kernel_00'}
    require(pins <= set(nets['ss_ucs_aclk_kernel_00']['ports']), 'CU clocks')
    summary = (root/'summary.rpt').read_text()
    require('All user specified timing constraints are met.' in summary, 'global timing')
    require(re.search(r'Device +: xcu250-figd2104',summary) and
            re.search(r'Design State +: Routed',summary), 'routed device')
    global_row = summary.split('WNS(ns)',1)[1].splitlines()[2].split()
    for i in (0,4,8):
        require(float(global_row[i])>=0 and int(global_row[i+2])==0 and
                int(global_row[i+3])>0, 'global endpoints')
    rows = [s.split() for s in summary.splitlines() if s.startswith(CLOCK+' ')]
    period, = [float(r[3]) for r in rows if r[1]=='{0.000']
    domain, = [r for r in rows if len(r)==13 and r[1]!='{0.000']
    for i in (1,5,9):
        require(float(domain[i])>=0 and int(domain[i+2])==0 and int(domain[i+3])>0, 'kernel timing')
    for name, i in [('kernel',1), ('hold',5)]:
        detail = (root/(name+'.rpt')).read_text()
        slack = re.search(r'Slack \(MET\)\s*:\s*([\d.]+)ns', detail)
        require(CLOCK in detail and slack and float(slack[1])==float(domain[i]), name)
    util = (root/'_x/reports/link/imp/impl_1_kernel_util_routed.rpt').read_text()
    require('Design State : Routed' in util, 'routed utilization')
    resources = {}
    for top in TOPS:
        row, = [s for s in util.splitlines() if re.match(rf'\|\s+{top}_1\s+\|', s)]
        values = list(map(int, re.findall(r'(\d+)\s+\[',row)))
        require(len(values)==6, 'resource columns')
        resources[top] = dict(zip(('LUT','LUTAsMem','FF','BRAM','URAM','DSP'), values))
    info = (root/'resident.info').read_text()
    require('xilinx_u250_gen3x16_xdma_4_1_202210_1' in info, 'U250 platform')
    instances = re.findall(r'^Instance:\s+(\S+)', info, re.M)
    require(sorted(instances)==sorted(t+'_1' for t in TOPS), 'instances')
    banks = {'hr32_fwd':0, 'hr16_fwd':1, 'hr16_inv':2, 'hr32_inv':3}
    for chunk in info.split('Instance:')[1:]:
        top = chunk.split()[0][:-2]
        require(re.findall(r'Memory: +bank(\d+)',chunk)==[str(banks[top])]*2, top+' memory')
    freq = re.search(r'Name:\s+ss_ucs_aclk_kernel_00\s+Type:\s+SCALABLE\s+'
                     r'Default Freq:\s+\d+ MHz\s+Requested Freq:\s+(\d+) MHz\s+'
                     r'Achieved Freq:\s+(\d+) MHz', info)
    require(freq and freq[1]==freq[2] and int(freq[2])==150 and period==6.666, 'clock')
    image = str(uuid.UUID(re.search(r'UUID \(xclbin\):\s+(\S+)',info)[1]))
    return dict(uuid=image, xclbin_sha256=bit, bd_sha256=digest(bd), clock_mhz=int(freq[2]),
                global_setup_ns=float(global_row[0]), global_hold_ns=float(global_row[4]),
                period_ns=period, setup_ns=float(domain[1]), hold_ns=float(domain[5]),
                pulse_ns=float(domain[9]), resources=resources, banks=banks, linked=linked)


if __name__=='__main__':
    print(json.dumps(route(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text())),indent=2))
