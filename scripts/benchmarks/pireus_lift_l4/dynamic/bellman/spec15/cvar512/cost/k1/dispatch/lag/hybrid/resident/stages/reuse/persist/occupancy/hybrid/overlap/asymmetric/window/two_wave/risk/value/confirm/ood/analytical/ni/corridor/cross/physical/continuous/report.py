"""Validate the W232 replays against the historical panels and pair by sequence."""
import csv
import gzip
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

arms = ['W0', 'W232', 'Resident', 'Flow']
src = Path(__file__).resolve().parent


def table(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def save(path, records):
    with open(path, 'w') as f:
        out = csv.DictWriter(f, fieldnames=records[0], lineterminator='\n')
        out.writeheader()
        out.writerows(records)


def historical(parent):
    ids = [int(row['seed']) for row in table(parent/'seeds.csv')]
    members = defaultdict(list)
    for row in table(parent/'members.csv'):
        members[int(row['sequence'])].append((int(row['seed']), int(row['eligible'])))
    expected = {}
    ticks, last = Counter(), Counter()
    for row in table(parent/'batches.csv'):
        seq = int(row['sequence'])
        if last[seq] == 0 and row['Value_width'] == '232' and row['Distance_width'] == '0':
            expected[seq, ticks[seq]] = tuple(int(row[name]) for name in ('path','votes','hits','ramp'))
        ticks[seq] += 1
        last[seq] = int(row['path'])
    assert len(ticks) == 192
    return ids, members, expected


def check():
    assert __debug__
    log = Path('job.log').read_text().splitlines()
    assert log[-1] == 'PASS' and 'NVIDIA L4' in log[2]
    for line in Path('protocol.sha').read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((src/name).read_bytes()).hexdigest() == digest
    tested = Path('tested.sha').read_text().splitlines()
    for line in Path('../../tested.sha').read_text().splitlines():
        if line.split()[1] not in ('run4', 'run10'):
            assert line in tested
    for line in tested:
        assert log.count(line.split()[1]+': OK') == 2
    hashes = {n:d for d,n in map(str.split, Path('logs.sha').read_text().splitlines())}

    def read(name):
        raw = gzip.decompress(Path(name+'.gz').read_bytes())
        assert hashlib.sha256(raw).hexdigest() == hashes.pop(name)
        return raw.decode().splitlines()

    sensors = np.array([list(map(float, line.split(',')[1:])) for line in read('sensors.csv')])
    assert np.isfinite(sensors).all()
    print('SM MHz, memory MHz, power W, temperature C, utilization %, n =', len(sensors))
    print(np.percentile(sensors, [0,50,100], axis=0))
    records = []
    for panel, directory, nroll in [(44277,'../../../..',216), (44507,'../../..',246)]:
        ids, members, expected = historical(Path(directory))
        for block in range(4):
            lines = read(f'{panel}-{block}.log')
            assert lines[-1] == 'PASS'
            pending = Counter((n,v,f,k) for n,k in [(21835,357),(len(ids),nroll)]
                              for v in range(4) for f in (-1,0,1))
            seqs = set()
            audits = []
            stream = iter(lines)
            for line in stream:
                tag, *fields = line.split()
                if tag == 'rollback':
                    pending[tuple(map(int,fields))] -= 1
                if tag == 'sequence':
                    seq, hot, cold, *indices = map(int,fields)
                    assert seq//48 == block and seq not in seqs and not audits
                    assert hot+cold == len(indices)
                    assert [(ids[j],int(i<hot)) for i,j in enumerate(indices)] == members[seq]
                    seqs.add(seq)
                if tag == 'audit':
                    v, route, wave, cursor = map(int,fields)
                    assert v == len(audits)
                    assert wave == (232 if v == 1 else cursor)
                    assert route or cursor == 1488
                    audits.append(route)
                if tag == 'case':
                    s, tick, route, votes, hits = map(int,fields)
                    assert seq == s and audits == [route]*4
                    audits.clear()
                    path, nv, nh, ramp = expected.pop((s,tick))
                    assert (path,nv,nh) == (route,votes,hits)
                    row = dict(panel=panel, sequence=s, tick=tick, route=route, ramp=ramp,
                               votes=votes, hits=hits)
                    for arm in arms:
                        name, *times = next(stream).split()
                        values = np.array(times, dtype=float)
                        assert name == 'times' and len(values) == 8
                        assert np.isfinite(values).all() and min(values) > 0
                        row[arm] = np.median(values)
                    records.append(row)
            assert not any(pending.values()) and len(seqs) == 48 and not audits
        assert not expected
    assert not hashes
    return records


def estimate(records):
    rng = np.random.default_rng(45371)
    weights = np.ones((20001,192))
    for family in range(6):
        weights[1:,np.arange(192)%48//8 == family] = rng.multinomial(32, [1/32]*32, size=20000)
    results, crossings = [], []
    for scope in ['all','ramp','44277','44507']:
        paths = {}
        for path in ['BB','BD','mix']:
            rows = [r for r in records if (scope=='all' or scope==str(r['panel']) or
                    (scope=='ramp' and r['ramp'])) and (path=='mix' or path==('BD' if r['route'] else 'BB'))]
            totals = np.zeros((192,5))
            for r in rows:
                totals[r['sequence']] += [1]+[r[k] for k in arms]
            draws = weights @ totals
            assert min(draws[:,0]) > 0
            latency = draws[:,1:]/draws[:,:1]
            paths[path] = latency
            for i, arm in enumerate(arms):
                row = dict(scope=scope, path=path, batches=len(rows), arm=arm)
                for key, values in [('us',latency[:,i]), ('Mps',65536/latency[:,i]),
                                    ('minus_W0',latency[:,i]-latency[:,0]),
                                    ('minus_W232',latency[:,i]-latency[:,1])]:
                    lo,hi = np.percentile(values[1:], [2.5,97.5])
                    for suffix,value in zip(['','_lo','_hi'], [values[0],lo,hi]):
                        row[key+suffix] = round(value,4)
                results.append(row)
        # Exploratory mix sensitivity, holding conditional costs fixed.
        for i in (2,3):
            bb = paths['BB'][:,1] - paths['BB'][:,i]
            bd = paths['BD'][:,i] - paths['BD'][:,1]
            if np.all(bb > 0) and np.all(bd > 0):
                fraction = bb/(bb+bd)
                lo, hi = np.percentile(fraction[1:], [2.5,97.5])
                crossings.append(dict(scope=scope, arm=arms[i], fraction_BD=fraction[0],
                                      lo=lo, hi=hi))
    if crossings:
        save('crossover.csv',crossings)
    save('effects.csv',results)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    data = check()
    save('observations.csv', data)
    estimate(data)
    print('PASS',len(data),'paired batches')
