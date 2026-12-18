"""Separate positive control. Clone lane zero of the old diagnostic, without perturbations."""
import struct
import subprocess
import sys
from pathlib import Path

replay = Path(sys.argv[1]).resolve()
pairs = subprocess.check_output([replay])
assert struct.unpack('<4q',pairs)==(28,-16,13,0)
for arm,expected in [('Fixed16',5771201),('Spec',11870118),('Guard',5739080)]:
    src = subprocess.check_output([replay,arm,'1'])
    header = src[:16]
    states = src[16:16+34816]
    offset = 16+34816
    samples = bytearray(src[offset:offset+252*512])
    for i in range(252):
        samples[i*512:(i+1)*512] = samples[i*512:i*512+2]*256
    samples[:512] = struct.pack('<h',1)*256
    offset += len(samples)
    row = src[offset:offset+256]
    assert struct.unpack('<32q',row)[19]==expected
    trace = src[offset+65536:offset+65536+2240]
    block = header[8:]+states+pairs*256+samples+row*256+trace*256
    Path(arm+'.input').write_bytes(header[:8]+block*64)
