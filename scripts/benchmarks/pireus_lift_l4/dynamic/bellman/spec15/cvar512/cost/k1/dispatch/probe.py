"""Sample 128 whole warps, one in each equal-width stratum. Never update state."""
from pathlib import Path
src = Path("Select.ptx").read_text()
src = src.replace("mov.u32 %block, %ctaid.x;", """mov.u32 %block, %ctaid.x;
    shr.u32 %tmp,%nc,12;
    mul.lo.u32 %idx,%block,2654435761;
    shr.u32 %idx,%idx,16;
    rem.u32 %idx,%idx,%tmp;
    mad.lo.u32 %block,%block,%tmp,%idx;""")
src = src[:src.index('    atom.global')] + '''    mov.u32 %slot,%ctaid.x;
    mul.wide.u32 %offset,%slot,4;
    add.u64 %queue,%queue,%offset;
    atom.global.add.u32 %slot,[%queue],1;
    bra done;
''' + src[src.index('rejectLane:'):]
src = src.replace("    observe:", """    observe:
    setp.eq.u32 %p,%t,15; @%p bra done;""")
assert src.count("bra done;")==2
Path("Probe.ptx").write_text(src)

# Window 16 writes only predictions 0..15. Keep the two diagnostic words.
for kernel in ('Select', 'Max', 'GatherMax', 'Probe'):
    s = Path(kernel+'.ptx').read_text()
    assert s.count('%trace,%i,2240')==1
    s=s.replace('%trace,%i,2240','%trace,%i,384')
    s=s.replace('%trace+2192','%trace+320').replace('%trace+2200','%trace+328')
    Path(kernel+'16.ptx').write_text(s)
