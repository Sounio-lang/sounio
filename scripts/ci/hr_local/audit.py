"""Fail closed on a missing II, changed CU, or packaged RTL drift."""
from pathlib import Path
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
import zipfile

TOPS = ('hr16_fwd', 'hr16_inv', 'hr32_fwd', 'hr32_inv')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(test, message):
    if not test:
        raise ValueError(message)


def frame(top, ref, n, offset=0, gap=False):
    dim = int(top[2:4])
    width = dim + (6 if dim == 16 else 2)
    stride = width + 2*dim
    require(len(ref) >= stride*(offset+n) and len(ref)%stride==0, 'reference length')
    inv = top.endswith('_inv')
    rows = [ref[i*stride:(i+1)*stride] for i in range(offset, offset+n)]
    require(all(r[:dim]==r[width+dim:] for r in rows), 'native recovery')
    x = [r[j+width if inv and j<dim else j] for j in range(width) for r in rows]
    y = [r[width+dim*inv+j] for j in range(dim) for r in rows]
    y.append(((n-int(gap))<<32) | n)
    return x,y


def transactions(top, path, vectors=Path(".")):
    # Vitis 2025.1 packs the two AXI memories consecutively, in big-endian words.
    import struct
    ref = list(map(int,(vectors/('v'+top[2:4]+'.txt')).read_text().split()))
    data = path.read_bytes()
    offset = 0
    results = []
    for n in (1024,67):
        words, = struct.unpack_from('>Q',data,offset)
        require(words==69632+65537, 'AXI depth')
        offset += 8
        x,y = frame(top,ref,n,gap=n==67)
        for pos, values in [(0,x),(69632,y)]:
            actual = struct.unpack_from('>'+str(len(values))+'q', data, offset+8*pos)
            require(actual==tuple(values), f'{path} {n} rows at {pos}')
        offset += 8*words
        results.append(dict(rows=n,valid=actual[-1]>>32,cycles=actual[-1]&0xffffffff,
                            matched_words=len(y)-1))
    require(data[offset:]==bytes.fromhex('5a5aa5a50f0ff0f0'),'transaction trailer')
    return results


def inspect(top, simulation):
    sol = Path(f'p_{top}/sol')
    rpt = sol/'syn/report'
    def parse(name):
        return ET.parse(rpt/f'{name}_csynth.xml')
    require(Path(top+'.exit').read_text().strip()=='0', top+' synthesis')
    xml = parse(top)
    result = {'source_sha256':digest(Path(top+'.cpp')),
              'estimate_ns':float(xml.findtext('.//EstimatedClockPeriod')),
              'resources':{r.tag:int(r.text) for r in xml.find('.//AreaEstimates/Resources')}}
    for module, loop in [('evaluate','issue'),('observe_Pipeline_sample','sample')]:
        node = parse(module).find('.//'+loop)
        require(node is not None and node.findtext('PipelineII')=='1', top+' '+loop)
        result[loop] = {'ii':1,'depth':int(node.findtext('PipelineDepth'))}
    xo = Path(top+'.xo')
    with zipfile.ZipFile(xo) as package:
        require(package.read(f'{top}/cpu_sources/{top}.cpp')==Path(top+'.cpp').read_bytes(), top+' source')
        kernel = ET.fromstring(package.read(f'{top}/kernel.xml')).find('.//kernel')
        require(kernel.get('name')==top and [a.get('name') for a in kernel.findall('.//arg')]==['src','dst','rows','gap'], top+' ABI')
        verilog = sorted((sol/'syn/verilog').glob('*.v'))
        require(any(p.name==top+'_evaluate.v' for p in verilog), top+' RTL')
        for p in verilog:
            data=package.read(f'ip_repo/xilinx_com_hls_{top}_1_0/hdl/verilog/{p.name}')
            # Vitis appends precisely this simulation-only include at XO export.
            if p.name==top+'.v':
                monitor=(f'\nreg find_df_deadlock = 0;\n// synthesis translate_off\n'
                         f'`include "{top}_hls_deadlock_detector.vh"\n// synthesis translate_on\n').encode()
                data=data.replace(monitor+b"\n",b'',1)
            require(p.read_bytes().rstrip()==data.rstrip(), p.name)
        result.update(xo_sha256=digest(xo),matched_rtl_files=len(verilog))
    if simulation:
        require(Path(top+'.sim.exit').read_text().strip()=='0',top+' XSIM')
        report = sol/f'sim/report/{top}_cosim.rpt'
        line, = [s for s in report.read_text().splitlines() if 'Verilog' in s]
        require(line.split('|')[2].strip()=='Pass',top+' cosim')
        tv = sol/'sim/tv'
        rtl = tv/f'rtldatafile/rtl.{top}.autotvout_gmem.dat'
        c = tv/f'cdatafile/c.{top}.autotvout_gmem.dat'
        stats = transactions(top,rtl)
        require(stats==transactions(top,c),top+' C/RTL')
        result.update(transactions=stats, rtl_trace_sha256=digest(rtl), c_trace_sha256=digest(c))
        result.update(verilog=line,report_sha256=digest(report))
    return result

if __name__=='__main__':
    print(json.dumps({k:inspect(k,'--sim' in sys.argv) for k in TOPS}, indent=2))
