"""Compare C/D PTX entry bodies modulo symbol and local label names."""
from pathlib import Path
import re

ptx=Path('factor.ptx').read_text()
for name in ('init','step','undo'):
    def body(k):
        symbol=name+str(k)
        text=ptx.split('.visible .entry '+symbol+'(')[1].split('\n}')[0]
        return re.sub(r'\$L__BB\d+_', '$L__BB_', text.replace(symbol+'_param_',name+'_param_'))
    c,d=body(2),body(3)
    print(name,len(c.splitlines()),len(d.splitlines()),'identical' if c==d else 'different')
