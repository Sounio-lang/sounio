"""Exercise trace rejection with a synthetic trace built from native vectors."""
from pathlib import Path
import struct
import sys

from verify import expected, replay


def controls(root):
    data = bytearray()
    faults = {}
    for top,i,n,y in expected(root):
        if i==1:
            faults[top+' masked slot'] = (len(data)+8*(len(y)-1)+4,1)
        if i==4:
            faults[top+' high bit'] = (len(data)+7,128)
            faults[top+' interval'] = (len(data)+8*(len(y)-1),1)
        data.extend(struct.pack('<'+str(len(y))+'q',*y))
    replay(root,data)
    for label,(index,mask) in faults.items():
        data[index] ^= mask
        try:
            replay(root,data)
        except ValueError:
            pass
        else:
            raise AssertionError(label)
        data[index] ^= mask
    print('Synthetic trace mutations rejected:',len(faults))


if __name__=='__main__':
    controls(Path(sys.argv[1]))
