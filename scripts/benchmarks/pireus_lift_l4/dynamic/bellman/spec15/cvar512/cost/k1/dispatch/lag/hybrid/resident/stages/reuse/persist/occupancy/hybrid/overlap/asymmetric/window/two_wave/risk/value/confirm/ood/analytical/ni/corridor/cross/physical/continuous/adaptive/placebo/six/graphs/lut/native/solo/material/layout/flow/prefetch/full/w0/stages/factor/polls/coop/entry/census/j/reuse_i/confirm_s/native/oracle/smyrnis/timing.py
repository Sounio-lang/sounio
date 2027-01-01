"""Run inside extracted raw logs, or replay from the receipt root."""
import csv, gzip, hashlib, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import report

def collect(kind, arch, out):
    device = {"89":"NVIDIA L4","121":"NVIDIA GB10"}[arch]
    assert not Path("errors").read_bytes()
    progress = Path("progress").read_text().splitlines()
    for filename in ("confirm.sha","runtime.sha","frozen.sha"):
        for line in Path(filename).read_text().splitlines():
            name = line.split()[1]
            assert name != "oracle" and name+": OK" in progress
    records, blocks, seen = [], [], set()
    for c in range(5):
        p = Path(str(c))
        assert not (p/"job.err").read_bytes()
        if kind == "control":
            data = report.read_panel(c,seen,device)
        else:
            first = 7471104 + 1900*1048576 + c*4096
            expected = list(range(1,27)) if kind == "bold" else list(range(first,first+4096))
            with (p/"seeds.csv").open() as f:
                assert [int(r["seed"]) for r in csv.DictReader(f)] == expected
            assert "scores: OK" in gzip.decompress((p/"job.log.gz").read_bytes()).decode().splitlines()
            data = report.audit_panel(c,expected,device)
        job,n,r,rows = data
        assert job+" PASS" in progress
        def seconds(name):
            return (int((p/(name+".end")).read_text())-int((p/(name+".begin")).read_text()))/1e9
        records.append([job,n,r,seconds("cpu"),seconds("host"),hashlib.sha256((p/"job.log.gz").read_bytes()).hexdigest()])
        # Timings in integer ns. Store only the measured wall slots, plus counts.
        a=rows[:,0,:].copy()
        a[:,1:]*=1000
        assert np.max(abs(a-np.rint(a)))<.01 and sum(a[:,0])==22016
        blocks.append(np.rint(a).astype("<i8"))
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/"wall.npy",np.stack(blocks),allow_pickle=False)
    for name in ("runtime.sha","confirm.sha","frozen.sha"):
        (out/name).write_bytes(Path(name).read_bytes())
    report.save(str(out/"validation"),[["job","cases","rollbacks","cpu_s","host_s","log_sha256"],*records])

def replay():
    rates={}
    rows=[["workload","device","metric","estimate","lo","hi"]]
    def add(label,a):
        rows.append([kind,label[0],label[1],*[round(x,6) for x in [a[0],*np.quantile(a[1:],[.025,.975])]]])
    for kind in ("control","novel","bold"):
        for arch in ("89","121"):
            p=Path(kind)/arch/"wall.npy"
            if not p.exists(): continue
            raw=np.load(p,allow_pickle=False)
            assert raw.shape==(5,192,17) and (raw>0).all()
            # Identical bootstrap weights pair the same schedule across runs.
            # Keep the original 3 x 17 row shape for report.bootstrap.
            full=np.zeros((5,192,3,17))
            full[:]=raw[:,:,None,:]
            sums=report.bootstrap(full.reshape(960,51))
            _,i,s,_,_=report.summary(sums)
            i=65536000/i[:,0]
            s=65536000/s[:,0]
            for arm,t in zip("IS",[i,s]):
                rates[kind,arch,arm]=t
                add((arch,arm+"_Mps"),t)
                if kind!="control":
                    add((arch,arm+"_vs_control_pct"),100*(t/rates["control",arch,arm]-1))
                if arch=="121":
                    add(("GB10_vs_L4",arm+"_pct"),100*(t/rates[kind,"89",arm]-1))
            add((arch,"S_vs_I_pct"),100*(s/i-1))
    report.save("throughput",rows)

if __name__=="__main__":
    if len(sys.argv)==1: replay()
    else: collect(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
