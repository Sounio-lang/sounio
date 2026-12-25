"""Replay archived HLS and AXI evidence without a Vivado installation."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from audit import digest, require, TOPS, transactions


def recheck(archive, vectors, receipts):
    receipts, vectors = receipts.resolve(), vectors.resolve()
    records = json.loads((receipts/'simulation.json').read_text())
    synth = json.loads((receipts/'synthesis.json').read_text())
    inputs = {name:sha for sha,name in map(str.split,(receipts/'inputs.sha256').read_text().splitlines())}
    require(set(records)==set(synth)==set(TOPS), 'top names')
    require(digest(archive/'tb.cpp')==inputs['tb.cpp'], 'test bench')
    for d in (16,32):
        name = f'v{d}.txt'
        require(digest(vectors/name)==inputs[name],name)
        rows = 1024*(3*d+(6 if d==16 else 2))
        require((archive/name).read_bytes().splitlines()[:rows]==
                (vectors/name).read_bytes().splitlines()[:rows], name+' prefix')
    for top in TOPS:
        record = records[top]
        require(all(record[k]==v for k,v in synth[top].items()), 'synthesis record')
        require(inputs[top+'.cpp']==record['source_sha256']==digest(archive/(top+'.cpp')), top)
        sol = archive/('p_'+top)/'sol'
        for module,loop in [('evaluate','issue'),('observe_Pipeline_sample','sample')]:
            node = ET.parse(sol/f'syn/report/{module}_csynth.xml').find('.//'+loop)
            require(int(node.findtext('PipelineII'))==record[loop]['ii']==1 and
                    int(node.findtext('PipelineDepth'))==record[loop]['depth'],top+' '+loop)
        report = sol/f'sim/report/{top}_cosim.rpt'
        require(digest(report)==record['report_sha256'] and record['verilog'] in report.read_text()
                and record['verilog'].split('|')[2].strip()=='Pass',top+' XSIM')
        for kind in ('c','rtl'):
            trace = sol/f'sim/tv/{kind}datafile/{kind}.{top}.autotvout_gmem.dat'
            require(digest(trace)==record[kind+'_trace_sha256'] and
                    transactions(top,trace,archive)==record['transactions'],top+' '+kind)
        print(top,'PASS')


if __name__=='__main__':
    recheck(*map(Path,sys.argv[1:]))
