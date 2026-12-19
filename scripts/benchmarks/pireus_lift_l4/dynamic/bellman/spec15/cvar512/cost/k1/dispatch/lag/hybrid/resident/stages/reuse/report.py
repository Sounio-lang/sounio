"""Compare paired medians and account for logical PTX global-memory bytes."""
import csv
import sys
import struct
from statistics import median, mean
from pathlib import Path
from collections import Counter

N = 65536
arms = ['B', 'D', 'Fused', 'Sample', 'Common', 'CommonB', 'CommonD']
parent = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('..')


def traffic(arm, packed, e, w, votes):
    # Logical payload only. RMW = one read plus one write.
    full = arm == 'Common'
    saved = N if full else 128 if arm == 'Sample' else 0
    prefix = N if full else 128
    calls = N + packed*e
    resumed = saved + packed*(e if full else votes if saved else 0)
    adds = N//32+w if full else votes
    # Three launch guards, state and flag, observations, H16K1, queue.
    read = 12*N + 138*(calls+prefix) + 32*(calls+prefix-resumed)
    read += 240*resumed + 514*e + packed*(4*N+8*e)
    read += 4*adds + (8 if full else 16) + 4
    # Initial diagnostics, prediction stream, snapshots, state and row,
    # risk trace, queue, probe counters, two resets and lookup outputs.
    write = 16*(calls+prefix) + 128*(calls+prefix-resumed)
    write += 240*saved + 392*N + 16*e + packed*8*e
    write += 4*adds + 20 + 20
    return read, write


def save(name, rows):
    with open(name+'.csv', 'w') as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        out.writeheader()
        for row in rows:
            out.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def read_batches():
    prev = (parent/'stages.log').read_text().splitlines()
    assert prev[0] == 'JOB=43201' and prev[-1] == 'PASS'
    old = [s.split()[1:12] for s in prev if s.startswith('batch ')]
    assert set((parent/'stages.sha').read_text().splitlines()[1:]) <= set(Path('reuse.sha').read_text().splitlines())
    if Path('fresh').exists():
        # No restore loads at cfg=5124 in the timed window.
        records = list(struct.iter_unpack('<18q252h', Path('fresh').read_bytes()))
        assert len(records) == 688 and max(abs(y) for r in records for y in r[20:36]) == 1086
    log = Path('reuse.log').read_text().splitlines()
    assert log[-1] == 'PASS'
    checks = Counter()
    rows = []
    for s in log:
        f = s.split()
        if f[0] == 'rollback':
            n, u, steps, path, count = map(int, f[1:])
            assert steps == 250 and (n, count) in [(21835, 357), (688, 11)]
            checks[n, u] += 1
        if f[0] != 'batch':
            continue
        assert f[1:12] == old[len(rows)]
        gradual, dwell, phase, age, pct, group, e, w, path, votes, hits, exact = map(int, f[1:13])
        raw = list(map(float, f[13:]))
        assert len(raw) == 63 and min(raw) > 0
        t = [median(raw[j:j+9]) for j in range(0, 63, 9)]
        kind = ('steady' if age > 0 else 'initial' if not phase else
                'ramp' if gradual else 'abrupt')
        row = dict(gradual=gradual, dwell=dwell, phase=phase, age=age, kind=kind,
                   pct=pct/4, grouped=group/4, eligible=e, warps=w, votes=votes,
                   hits=hits, sampled=path, exact=exact, **dict(zip(arms,t)))
        for arm in arms[2:5]:
            p = exact if arm == 'Common' else path
            row[arm+'_read'], row[arm+'_write'] = traffic(arm, p, e, w, votes)
            row[arm+'_selection'] = t[p]-min(t[:2])
            row[arm+'_total'] = row[arm]-min(t[:2])
        row['common_forced_regret'] = t[5+exact]-min(t[5:])
        row['common_sampled_regret'] = t[5+path]-min(t[5:])
        rows.append(row)
    assert len(old) == len(rows) == 1872
    assert checks == Counter((n,u) for n in (21835,688) for u in range(7))
    return rows


rows = read_batches()
save('batches', rows)
summary = []
for kind in ['all', 'ramp', 'abrupt', 'steady', 'initial']:
    sub = [r for r in rows if kind == 'all' or r['kind'] == kind]
    def avg(k):
        return mean(r[k] for r in sub)
    for a in arms[2:5]:
        t = avg(a)
        rd, wr = (avg(a+'_'+k)/2**20 for k in ['read','write'])
        summary.append(dict(kind=kind, arm=a, n=len(sub), us=t, Mps=N/t,
                            gain_pct=100*(avg('Fused')/t-1),
                            read_MiB=rd, write_MiB=wr, total_MiB=rd+wr,
                            selection_us=avg(a+'_selection'), total_us=avg(a+'_total'),
                            forced_common_us=avg('common_forced_regret' if a=='Common' else 'common_sampled_regret'),
                            D=sum(r['exact' if a=='Common' else 'sampled'] for r in sub),
                            changed=sum(r['exact'] != r['sampled'] for r in sub),
                            wins=sum(r[a]<r['Fused'] for r in sub)))
assert summary[3]['n'] == 144
save('summary', summary)
print('PASS', len(rows), 'paired batches')
