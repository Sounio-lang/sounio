"""Admit a previously linked image only for byte-identical native code and RTL."""
import json
from pathlib import Path
import sys

from audit import TOPS, digest, require
from recheck import recheck
from route import route


def verify_native(stage, hls, rtl, build, receipts):
    # audit.py runs on the new synthesis with the exact XOs used by the linker.
    fresh = json.loads(hls.read_text())
    expected = json.loads((receipts/'synthesis.json').read_text())
    require(fresh==expected and set(fresh)==set(TOPS),'changed synthesis or packaged RTL')
    require((stage/'inputs.sha256').read_bytes()==(receipts/'inputs.sha256').read_bytes(),
            'changed inputs or driver')
    for row in (stage/'inputs.sha256').read_text().splitlines():
        sha,name = row.split()
        require(digest(stage/name)==sha,name)
    for top in TOPS:
        name = top+'.cpp'
        require(fresh[top]['source_sha256']==digest(stage/name) and
                (stage/name).read_bytes()==(rtl/name).read_bytes(),top+' source')
        require('SIO_FPGA_RESIDENT_OK '+top[-3:] in (stage/(top+'.log')).read_text().splitlines(),
                top+' missing compiler marker')
    sim = json.loads((receipts/'simulation.json').read_text())
    routed = route(build,sim)
    require(routed==json.loads((receipts/'route.json').read_text()),'changed implementation')
    recheck(rtl,stage,receipts)
    print('HR_NATIVE_REUSE_PASS',routed['uuid'],routed['xclbin_sha256'])


if __name__=='__main__':
    verify_native(*(Path(arg).resolve() for arg in sys.argv[1:]))
