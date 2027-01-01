"""Secondary sensitivity check. Reverse layout order and time ready first."""
from pathlib import Path
import sys
src=Path(sys.argv[1]).read_text().replace('k=(rep+i)%5','k=(rep-i)%5')
before='''                cp=measure(copy) if k!=4 else 0.
                step_us=measure(step)
                reset()
'''
assert src.count(before)==1
src=src.replace(before,'')
after='                single=measure(one)\n'
assert src.count(after)==1
src=src.replace(after,after+'                reset()\n'+before)
Path('run.py').write_text(src)
