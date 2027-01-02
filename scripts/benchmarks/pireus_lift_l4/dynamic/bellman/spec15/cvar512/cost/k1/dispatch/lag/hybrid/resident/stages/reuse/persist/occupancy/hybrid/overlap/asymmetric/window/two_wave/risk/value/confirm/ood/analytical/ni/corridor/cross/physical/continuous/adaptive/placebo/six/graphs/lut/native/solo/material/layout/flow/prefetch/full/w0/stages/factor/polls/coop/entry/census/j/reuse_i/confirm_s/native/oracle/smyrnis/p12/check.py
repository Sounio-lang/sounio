"""Compile the literal projection and require a Madaros diagnostic for each mutation."""
import re,subprocess,sys
from pathlib import Path
if not __debug__:
    raise RuntimeError("Projection verification requires enabled assertions")
cc=sys.argv[1]
src=Path(__file__).with_name('projection.sio').read_text()
def check(text,ok):
    path=Path('projection.sio' if ok else 'invalid.sio').resolve()
    path.write_text(text)
    result=subprocess.run([cc,'--check',path],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if ok:
        assert result.returncode==0 and 'check: OK' in result.stdout,result.stdout
    else:
        assert result.returncode!=0 and 'error[E042]' in result.stdout,result.stdout
check(src,True)
tested=0
for match in re.finditer(r'let (gate|e\d+): .*? = (\d+)$',src,re.M):
    slot=match[1]
    for value in ([1] if slot=='gate' else [8,9,10,11,16,(int(match[2])+1)%8]):
        check(src[:match.start(2)]+str(value)+src[match.end(2):],False)
        tested+=1
assert tested==73
print('Madaros accepted projection; E042 for',tested,'negative cases')
exe=Path('projection').resolve()
with open('build.log','w') as log:
    subprocess.run([cc,'--native-v2-compile',Path('projection.sio').resolve(),exe],
                   check=True,stdout=log,stderr=subprocess.STDOUT)
exe.chmod(0o700)
gate,*slots=map(int,subprocess.check_output([exe]).split())
assert gate==0 and sorted(slots)==[*range(8),*range(12,16)]
assert slots[:4]==list(range(4)) and slots[4:8]==[6,4,5,7]
assert slots[8:]==[i^9 for i in slots[4:8]]
packed=[x if x<8 else x-4 for x in slots]
assert sorted(packed)==list(range(12))
Path('slots.h').write_text('// Generated from projection.sio\n'+''.join(
    f'#define P12_{i} {v}\n' for i,v in enumerate(packed)))
print('logical',slots,'physical',packed)
