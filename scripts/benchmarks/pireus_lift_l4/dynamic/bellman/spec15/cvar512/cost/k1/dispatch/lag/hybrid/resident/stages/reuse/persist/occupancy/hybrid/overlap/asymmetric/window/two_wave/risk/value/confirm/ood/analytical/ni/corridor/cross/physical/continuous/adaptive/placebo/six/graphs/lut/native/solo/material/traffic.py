"""Separate admission counters, never linked into timed runs."""
from pathlib import Path
import sys
src=Path(sys.argv[1]).read_text()
anchor='                            let header = groups+batch*56'
assert src.count(anchor)==1
src=src.replace('while mode < 5 {','while mode < 4 {').replace(anchor,'''                            if mode == 3 {
                                if ce_d2h(&g,cpu as *mut u8,read_i64(p,19),48) != 0 { return 50 }
                                print("traffic ");print_int(batch);print(" ");print_int(arm)
                                print(" ");print_int(word32(cpu,11))
                                if ce_d2h(&g,cpu as *mut u8,read_i64(p,23),4) != 0 { return 51 }
                                print(" ");print_int(word32(cpu,0));println("")
                            }
'''+anchor)
Path('count.sio').write_text(src)
for label in ('','Fused','Indirect'):
    file=Path(label+'Flow16.ptx')
    code=file.read_text()
    assert code.count('    admitted:')==1
    Path('count'+file.name).write_text(code.replace('    admitted:','''    admitted:
    ld.param.u64 %offset,[control];
    @%leader atom.global.add.u32 %tmp,[%offset+44],1;'''))
