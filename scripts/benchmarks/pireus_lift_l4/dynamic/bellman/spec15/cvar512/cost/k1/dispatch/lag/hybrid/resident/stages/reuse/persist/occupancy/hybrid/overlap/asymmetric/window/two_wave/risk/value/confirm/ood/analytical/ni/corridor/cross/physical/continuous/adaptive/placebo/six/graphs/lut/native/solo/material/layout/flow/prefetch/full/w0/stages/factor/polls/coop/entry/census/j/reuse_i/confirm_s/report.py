"""Check physical graph assignments and replay the preregistered paired analysis."""
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

layouts = ("ISSI", "SIIS", "IIII", "SSSS")


def read_panel(c, seen, device="NVIDIA L4"):
    p = Path(str(c))
    seeds = [int(r["seed"]) for r in csv.DictReader((p/"seeds.csv").open())]
    assert seeds == sorted(set(seeds)) and seen.isdisjoint(seeds)
    assert {(i-7471104)//1048576 for i in seeds} == set(range(1500,1820))
    assert all(0 <= (i-7471104)%1048576-1026048-4096*c < 1024 for i in seeds)
    seen.update(seeds)
    return audit_panel(c, seeds, device)


def audit_panel(c, seeds, device):
    """Shared graph audit after the caller validates the cohort manifest."""
    p = Path(str(c))
    job = (p/"jobid").read_text().strip()
    log = gzip.decompress((p/"job.log.gz").read_bytes()).decode().splitlines()
    assert log[0]=="JOB="+job and device in log[2] and log[-1]=="PASS"
    assert [l for l in log if l.startswith("verified ")] == [f"verified {i}" for i in range(5)]
    assert log.count(f"cohort {c}")==1
    for i in range(4):
        assert log.count(f"resources {i} 8 128")==4
    for path in (Path("confirm.sha"),Path("frozen.sha"),p/"panel.sha",p/"data.sha"):
        for line in path.read_text().splitlines():
            assert line.split()[1]+": OK" in log
    def checked(name):
        data = gzip.decompress((p/(name+".gz")).read_bytes())
        assert sha256(data).hexdigest()+"  "+name in (p/"data.sha").read_text()
        return data
    oracle = checked("oracle.log").decode().splitlines()
    assert "oracle H16K1 C=21835 rollback=357 eligible=486" in oracle
    fresh, = [l for l in oracle if l.startswith("fresh ")]
    assert fresh.startswith(f"fresh {len(seeds)} eligible=")
    g = np.frombuffer(checked("groups"),dtype="<u8").reshape(22018,7)[2:].astype(int)
    seq,tick,route = g[:,:3].T
    counts = np.bincount(seq)
    schedule = seq[tick==0]
    assert np.array_equal(np.sort(schedule),np.arange(192))
    assert np.all(route<2) and np.all(route>=0)
    prev = np.where(tick==0,2,np.roll(route,1))
    t = np.zeros((192,4,2,4))
    ev = np.zeros((len(g),4,4))
    it = 0
    for l in log:
        if l.startswith("time "):
            i,n,rep,arm,layout,slot,gpu,wall = map(int,l.split()[1:])
            assert i==schedule[it//32] and n==counts[i] and rep==it//4%2
            assert layout==(i+c+(0,1,3,2)[it//8%4])%4
            assert slot==(3-it%4 if (i//4+c+rep)%2 else it%4)
            assert layouts[layout][slot]=="IS"[arm] and gpu>0 and wall>0
            t[i,layout,rep,slot] = wall
            it += 1
        if l.startswith("stage "):
            r,j,a,x,y,z,end = map(int,l.split()[1:])
            assert rep==r==0 and a==arm and 2<=j<22018 and seq[j-2]==i
            assert 0<=x<=y<=z<end and not ev[j-2,layout,slot]
            ev[j-2,layout,slot] = end-z
    assert it==192*32 and np.all(t>0) and np.all(ev>0)
    rows = np.zeros((192,3,17))
    rows[:,0,0] = counts
    rows[:,0,1:] = t[:,:,1,:].reshape(192,16)/1000
    for j,r in enumerate((1,0),1):
        mask = (prev==1)&(route==r)
        np.add.at(rows[:,j,0],seq[mask],1)
        np.add.at(rows[:,j,1:],seq[mask],ev[mask].reshape(-1,16)/1000)
    return job,len(seeds),int(fresh.split("rollback=")[1]),rows


def save(name,rows):
    with open(name+'.csv','w') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)


def bootstrap(source):
    rng = np.random.default_rng(59273)
    draws = rng.integers(0,5,(50000,5))
    sums = np.empty((50001,source.shape[1]))
    sums[0] = source.sum(0)
    for start in range(0,50000,500):
        idx = np.empty((500,5,192),int)
        for family in range(6):
            keys = np.flatnonzero(np.arange(192)%48//8==family)
            idx[:,:,keys] = rng.choice(keys,(500,5,32))
        idx += 192*draws[start:start+500,:,None] + 960*np.arange(500)[:,None,None]
        weights = np.bincount(idx.ravel(),minlength=500*960).reshape(500,960)
        sums[start+1:start+501] = weights@source
    return sums


def summary(sums):
    """Times per batch indexed by draw, metric, layout and capture slot."""
    data = sums.reshape(-1,3,17)
    assert np.all(data[:,:,0]>0)
    us = (data[:,:,1:]/data[:,:,:1]).reshape(-1,3,4,4)
    outer = us[:,:,:,(0,3)].mean(-1)
    inner = us[:,:,:,(1,2)].mean(-1)
    i = (outer[:,:,0]+inner[:,:,1])/2
    s = (inner[:,:,0]+outer[:,:,1])/2
    return us,i,s,outer,inner


def report():
    seen = set()
    for root in (Path(".."),Path("../../../../../../../../..")):
        for p in root.glob("[0-4]/seeds.csv"):
            seen.update(int(r["seed"]) for r in csv.DictReader(p.open()))
    assert len(seen)==67601+68060
    assert set(Path("confirm.sha").read_text().splitlines()[1:]) <= set(Path("../reuse.sha").read_text().splitlines())
    jobs = [["job","seeds","rollbacks","arm","wall_Mps","DD_us","DB_us"]]
    panels = []
    for c in range(5):
        job,n,k,rows = read_panel(c,seen)
        panels.append(rows.reshape(192,-1))
        for arm,v in zip("IS",summary(rows.sum(0))[1:3]):
            jobs.append([job,n,k,arm,65536/v[0,0],*v[0,1:]])
    summarize(jobs, panels)


def summarize(jobs, panels):
    assert len(set(r[0] for r in jobs[1:]))==5
    save("jobs",jobs)
    draws = bootstrap(np.vstack(panels))
    print("batches, DD, DB",draws[0,::17])
    us,i,s,outer,inner = summary(draws)
    results = [["comparison","metric","estimate","lo","hi","test"]]
    def emit(name,metric,v,lower=None,upper=None):
        lo,hi = np.percentile(v,[2.5,97.5])
        test = ""
        if lower is not None or upper is not None:
            passed = lo>lower if lower is not None else hi<upper
            test = "PASS" if passed else "FAIL"
        results.append([name,metric,*np.round([v[0],lo,hi],6),test])
    for name,v in (("I",i),("S",s)):
        emit(name,"Mps",65536/v[:,0])
        emit(name,"DD_us",v[:,1])
        emit(name,"DB_us",v[:,2])
    def compare(name,a,b,primary=False):
        emit(name,"gain_pct",100*(a[:,0]/b[:,0]-1),lower=0 if primary else None)
        emit(name,"DD_saved_us",a[:,1]-b[:,1],lower=.5 if primary else None)
        emit(name,"DB_added_us",b[:,2]-a[:,2],upper=2 if primary else None)
    compare("S_vs_I",i,s,True)
    compare("ISSI",outer[:,:,0],inner[:,:,0])
    compare("SIIS",inner[:,:,1],outer[:,:,1])
    for j in (2,3):
        compare(layouts[j]+"_inner_vs_outer",outer[:,:,j],inner[:,:,j])
    save("results",results)
    save("slots",[["layout","slot","arm","wall_us","DD_us","DB_us"]]+[
        [name,k,arm,*us[0,:,j,k]] for j,name in enumerate(layouts) for k,arm in enumerate(name)])


if __name__=="__main__":
    report()
