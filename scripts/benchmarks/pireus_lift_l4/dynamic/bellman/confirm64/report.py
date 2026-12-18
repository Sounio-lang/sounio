"""Offline verification and paired inference. No fitting or model selection."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = ['fixed', 'gram', '8RB']
PANELS = np.arange(60, 124)
AGES = np.arange(10, 17)
manifest = (ROOT / 'frozen.sha256').read_text().splitlines()
hashes = {k: h for h, k in map(str.split, manifest)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(file, header, rows):
    with open(file + '.csv', 'w', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(header.split())
        writer.writerows(rows)


def read(prefix, manifest=manifest):
    hashes = {k: h for h, k in map(str.split, manifest)}
    log = Path(prefix + '.log').read_text().splitlines()
    assert 'NVIDIA L4' in log[2]
    assert not any('DIFF' in line or 'FAIL' in line for line in log)
    assert log[3:3+len(hashes)] == [f'{k}: OK' for k in hashes]
    assert log[3+len(hashes):3+2*len(hashes)] == manifest
    print(prefix, log[0])
    return iter(log[3+2*len(hashes):]), Path(prefix + '.csv').read_bytes().splitlines(True)


def seeds(panel, n, noise):
    return 7471104 + panel*1048576 + noise*512 + 256*(n == 250) + np.arange(256 if n == 250 else 250)


def check_blocks(stop=124):
    blocks = set()
    for panel in range(stop):
        for n in (250, 4000):
            for noise in range(2):
                for seed in seeds(panel, n, noise):
                    for j in range(1 + (n == 4000)):
                        block = seed % 32 + 320*(seed//32) + 32*j
                        assert block not in blocks
                        blocks.add(block)
    assert len(blocks) == stop*1512


def held(start=60, names=NAMES, manifest=manifest):
    hashes = {k: h for h, k in map(str.split, manifest)}
    log, raw = read('held', manifest)
    pos = 0
    records, events, panels = [], [], []
    for first in range(start, start+64, 8):
        assert next(log) == f'BATCH {first}'
        assert next(log).endswith(f'  states{first}')
        event_hash = next(log).split()[0]
        count, filename = next(log).split()
        assert filename == f'events{first}'
        chunk = raw[pos:pos+int(count)]
        pos += len(chunk)
        assert digest(b''.join(chunk)) == event_hash
        x = np.loadtxt(chunk, delimiter=',', dtype=np.int64)
        events.append(x)
        expected = [(seed, w) for p in range(first, first+8) for n in (250, 4000)
                    for noise in (0, 1) for w in (224, 288) for seed in seeds(p, n, noise)]
        assert len(expected) == 16192
        panels.extend(np.repeat(np.arange(first, first+8), 2024))
        batch = []
        for name in names + list(map(str, AGES)):
            assert next(log) == 'CASE ' + name
            kernel = name if name in names else 'counterfactual'
            assert next(log) == hashes[kernel + '.ptx'] + '  dyn.ptx'
            assert next(log) == 'MATCH_PASS'
            chunk = raw[pos:pos+len(expected)]
            pos += len(chunk)
            assert next(log) == digest(b''.join(chunk)) + '  scores'
            data = np.loadtxt(chunk, delimiter=',', dtype=np.int64)
            assert np.array_equal(data[:, :2], expected)
            batch.append(data)
        records.append(np.stack(batch, axis=1))
    assert next(log, None) is None and pos == len(raw)
    return np.concatenate(records), np.concatenate(events), np.array(panels)


def decisions(data, x, panels):
    hit = data[:, 0, 2] == 3
    assert np.array_equal(data[hit, 0, :2], x[:, [1, 5]])
    assert np.array_equal(panels[hit], x[:, 0])
    assert np.all(data[~hit, :3, 3] == data[~hit, 0, 3, None])
    assert np.array_equal(data[hit, 0, 3], x[:, 8])
    assert np.array_equal(data[hit, 1, 2:], x[:, 9:11])
    assert np.array_equal(data[hit, 3:, 3], x[:, 11::6])
    assert np.all(data[hit, 3:, 2] == AGES)
    var = x[:, 6, None]
    _, tr, det, loss, inn, grad = x[:, 11:].reshape(-1, 7, 6).transpose(2, 0, 1)
    assert np.all((tr > 0) & (tr < 2**29) & (det >= 0) & (4*det <= tr**2))
    eligible = AGES >= x[:, 7, None]
    assert np.all((loss > 8192*var) == eligible)
    weights = (ROOT.parent / 'models.json').read_bytes()
    assert digest(weights) == hashes['models.json']
    trees = json.loads(weights)['8RB']

    def predict(tree, j):
        if isinstance(tree, int):
            return tree
        key, left, right = tree
        op = key.rstrip('0123456789')
        k = int(key[len(op):])
        test = {'rho': 32*det >= k*tr**2, 'energy': tr >= k*var,
                'var': np.broadcast_to(var >= k, tr.shape), 'held': loss >= 256*k*var,
                'inn': inn >= k*var, 'grad': grad >= k*tr}[op]
        return np.where(test[:, j], predict(right, j), predict(left, j))

    early = np.ones_like(eligible)
    for j in range(6):
        early[:, j] = predict(trees[str(10+j)], j) <= 0
    gram = (8*det >= tr**2) & (tr >= 32*var)
    gram[:, -1] = True
    for k, policy in [(1, gram), (2, early)]:
        t = (eligible & policy).argmax(axis=1)
        assert np.array_equal(np.minimum(data[hit, k, 2], 16), 10+t)
        assert np.array_equal(data[hit, k, 3], x[:, 11::6][np.arange(len(t)), t])
    return hit, eligible


def estimate(data, x, panels):
    hit, eligible = decisions(data, x, panels)
    metrics, contrasts, by_panel, ages = [], [], [], []
    diagnostic = []
    rng = np.random.default_rng(41810)
    for w, label in [(288, 'C'), (224, 'B')]:
        all_event = data[:, 0, 1] == w
        selected = hit & all_event
        sub = data[selected]
        group = panels[selected] - 60
        m = len(sub)
        print(label, m, 'crossings')
        sse = sub[:, :3, 3]
        rm = np.sqrt(sse/250)
        forced = np.sqrt(sub[:, 3:, 3]/250)
        reg = rm - forced.min(axis=1, keepdims=True)
        allowed = eligible[x[:, 5] == w]
        feasible = rm - np.where(allowed, forced, np.inf).min(axis=1, keepdims=True)
        assert np.all(feasible >= 0)
        # Post hoc accounting only. Differences sum to the primary contrast
        # times the crossing count. Pooled RMSE instead follows total SSE.
        change = rm[:, 2] - rm[:, 0]
        for age in [0, *AGES]:
            keep = (sub[:, 2, 2] == age) if age else np.ones(m, dtype=bool)
            if keep.any():
                v = change[keep]
                diagnostic.append([label, age or 'all', len(v), (v < 0).sum(), (v == 0).sum(),
                                   (v > 0).sum(), -v[v < 0].sum(), v[v > 0].sum(), v.sum(),
                                   (sse[keep, 2] - sse[keep, 0]).sum()])
        summary = np.column_stack([feasible, reg, sse/250, np.ones(m)])
        totals = np.zeros((64, summary.shape[1]))
        np.add.at(totals, group, summary)
        for i, p in enumerate(PANELS):
            row = totals[i]
            if row[-1]:
                by_panel.append([label, p, int(row[-1]), *(row[:3]/row[-1]),
                                 (row[2]-row[0])/row[-1], (row[2]-row[1])/row[-1]])
        for k, name in enumerate(NAMES):
            metrics.append([label, name, m, feasible[:, k].mean(), reg[:, k].mean(),
                            rm[:, k].mean(), np.sqrt(sse[:, k].mean()/250),
                            np.sqrt(data[all_event, k, 3].mean()/250)])
            t = np.full(m, 16) if k == 0 else np.minimum(16, sub[:, k, 2])
            ages.append([label, name, *np.bincount(t-10, minlength=7)])
        for unit, table in [('stream', summary), ('panel', totals)]:
            n = len(table)
            samples = [table.sum(axis=0, keepdims=True)]
            for _ in range(50):
                weight = rng.multinomial(n, np.full(n, 1/n), size=200)
                samples.append(weight @ table)
            draws = np.concatenate(samples)
            draws = draws[draws[:, -1] > 0]
            draws /= draws[:, -1, None]
            for k, name in enumerate(NAMES[:2]):
                delta = sse[:, 2]-sse[:, k]
                with np.errstate(invalid='ignore', divide='ignore'):
                    values = {'delta_regret': draws[:, 2]-draws[:, k],
                              'gain_feasible_pct': 100*(1-draws[:, 2]/draws[:, k]),
                              'gain_unrestricted_pct': 100*(1-draws[:, 5]/draws[:, k+3]),
                              'delta_pooled': np.sqrt(draws[:, 8])-np.sqrt(draws[:, k+6])}
                for metric, v in values.items():
                    reps = v[1:][np.isfinite(v[1:])]
                    bounds = np.percentile(reps, [2.5, 97.5]) if len(reps) else ('', '')
                    contrasts.append([label, unit, name, metric, v[0], *bounds, len(reps),
                                      (delta < 0).sum(), (delta == 0).sum(), (delta > 0).sum()])
    save('metrics', 'event arm n feasible unrestricted mean_rmse pooled_rmse all_pooled', metrics)
    save('contrasts', 'event unit reference metric estimate lo hi usable wins ties losses', contrasts)
    save('panels', 'event panel n fixed gram learned d_fixed d_gram', by_panel)
    save('diagnostic', 'event age n wins ties losses saved_rmse lost_rmse net_rmse net_sse', diagnostic)
    save('stops', 'event arm t10 t11 t12 t13 t14 t15 t16', ages)


def speed(panels=(60, 92, 123), names=NAMES, manifest=manifest):
    hashes = {k: h for h, k in map(str.split, manifest)}
    log, raw = read('speed', manifest)
    pos = 0
    rates = defaultdict(list)
    rows = []
    for r, panel in enumerate(panels):
        for n in [250, 4000]:
            for noise in (0, 1):
                assert next(log) == f'TABLE {panel} {n} {noise}'
                assert next(log).endswith('  table')
                for j in range(len(names)):
                    name = names[(r+j+noise) % len(names)]
                    assert next(log) == 'CASE ' + name
                    assert next(log) == hashes[name + '.ptx'] + '  dyn.ptx'
                    launches, forks = set(), []
                    for line in log:
                        if line == 'DYNAMIC_PASS':
                            break
                        if line.startswith('FORK_PASS'):
                            forks.append(int(line.split()[1]))
                        if line.startswith(('REPLAY ', 'ASYNC ')):
                            method, *times = line.split()
                            t, dev, wall, submit = map(int, times)
                            assert min(dev, wall, submit) > 0 and 0 <= t < 23
                            assert (method, t) not in launches
                            launches.add((method, t))
                            if t >= 2:
                                rates[name, n, method, panel].append(wall)
                    assert len(launches) == 46 and forks == [9, 14, 18]
                    expected = seeds(panel, n, noise)
                    chunk = raw[pos:pos+len(expected)]
                    pos += len(chunk)
                    assert next(log) == digest(b''.join(chunk)) + '  score'
                    for seed, row in zip(expected, csv.reader(b''.join(chunk).decode().splitlines())):
                        cfg = {'fixed': 67, 'gram': 71}.get(name, 80)*64+4
                        assert list(map(int, row[:6])) == [panel, 0, cfg, seed, n, noise]
                        assert row[41:43] == ['2', '0']
                        assert [s for s in row[49].split(';') if s.endswith('r')] == ['95r', '245r']
    assert pos == len(raw) and next(log, None) is None
    assert len(rates) == 4*len(names)*len(panels) and all(len(v) == 42 for v in rates.values())
    for n in (250, 4000):
        for method in ('ASYNC', 'REPLAY'):
            for name in names:
                v = [16e6 / np.median(rates[name, n, method, p]) for p in panels]
                rows.append([n, method, name, np.median(v), *v])
    save('throughput', 'steps launch arm median_Gsamples_s ' + ' '.join(f'p{p}' for p in panels), rows)


if __name__ == '__main__':
    if '--speed' not in sys.argv:
        check_blocks()
        estimate(*held())
    if '--held' not in sys.argv:
        speed()
