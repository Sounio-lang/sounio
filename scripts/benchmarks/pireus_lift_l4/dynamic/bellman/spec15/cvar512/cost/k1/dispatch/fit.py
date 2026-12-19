from statistics import median
from pathlib import Path

lines = Path("dev.log").read_text().splitlines()
assert lines[-1] == "PASS"
with open("policy","w") as out:
    for line in lines:
        if not line.startswith("cell "): continue
        _,n,d,g,steps,e,w,_,_,*samples = line.split()
        if steps != "16": continue
        t = list(map(float,samples))
        assert len(t)==30
        print(n,int(e)/int(n),32*int(w)/int(n),median(t[:15])-median(t[15:]),file=out)
