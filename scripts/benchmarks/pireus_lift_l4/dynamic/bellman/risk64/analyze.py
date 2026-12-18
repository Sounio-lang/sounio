"""Verify frozen decisions, then estimate paired risk and error contrasts."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from confirm64.report import AGES, check_blocks, digest, held, save, speed
from train import features, predict

ARMS = ['fixed', '8RB', 'Late15', 'Risk']
PAIRS = [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (1, 0)]
MANIFEST = (ROOT / 'frozen.sha256').read_text().splitlines()


def verify(data, x, panels):
    weights = (ROOT / 'models.json').read_bytes()
    assert digest(weights) + '  models.json' in MANIFEST
    trees = json.loads(weights)
    assert trees['8RB'] == json.loads((ROOT.parent / 'models.json').read_text())['8RB']
    assert trees['Late15']['15'] == trees['8RB']['15']
    hit = data[:, 0, 2] == 3
    assert np.array_equal(data[hit, 0, :2], x[:, [1, 5]])
    assert np.array_equal(panels[hit], x[:, 0])
    assert np.all(data[~hit, :4, 3] == data[~hit, 0, 3, None])
    assert np.array_equal(data[hit, 0, 3], x[:, 8])
    assert np.array_equal(data[hit, 4:, 3], x[:, 11::6])
    assert np.all(data[hit, 4:, 2] == AGES)
    assert np.all(data[hit, 2, 2] >= 15)
    eligible = AGES >= x[:, 7, None]
    assert np.all((x[:, 14::6] > 8192*x[:, 6, None]) == eligible)
    rich = features(x, True)
    for k, arm in enumerate(ARMS[1:], 1):
        stops = np.ones_like(eligible)
        for j in range(6):
            inputs = {key: value[:, j] for key, value in rich.items()}
            stops[:, j] = predict(trees[arm][str(j+10)], inputs) <= 0
        t = (eligible & stops).argmax(axis=1)
        assert np.array_equal(data[hit, k, 2], t+10)
        assert np.array_equal(data[hit, k, 3], x[:, 11::6][np.arange(len(x)), t])
    return hit, eligible


def tail_plan(loss):
    # Sort once. Weights change in each resample. Zero losses need no storage.
    order = np.argsort(-loss)
    order = order[loss[order] > 0]
    return order, -np.diff(loss[order], append=0.0)


def es95(plan, weights, mass):
    # Integrate the descending empirical quantile to exactly 5% of mass.
    order, drops = plan
    if not order.size:
        return np.zeros(len(weights))
    cumulative = weights[:, order].cumsum(axis=1)
    limit = mass / 20.0
    return np.minimum(cumulative, limit[:, None]) @ drops / limit


def bootstrap(regret, harm, mse, groups, rng):
    m = len(regret)
    tail = [tail_plan(col) for col in np.column_stack([regret, harm]).T]
    linear = np.column_stack([regret, mse, harm > 16])
    def stats(weights):
        mass = weights.sum(axis=1)
        means = weights @ linear / mass[:, None]
        return np.stack([means[:, :4],
                         np.column_stack([es95(p, weights, mass) for p in tail[:4]]),
                         np.sqrt(means[:, 4:8]),
                         np.column_stack([es95(p, weights, mass) for p in tail[4:]]),
                         100*means[:, 8:]], axis=1)
    draws = [stats(np.ones((1, m)))]
    n = 64 if groups is not None else m
    for _ in range(100):
        weights = rng.multinomial(n, np.full(n, 1/n), size=100)
        if groups is not None:
            weights = weights[:, groups]
            weights = weights[weights.sum(axis=1) > 0]
        draws.append(stats(weights))
    return np.concatenate(draws)


def estimate(data, x, panels):
    hit, eligible = verify(data, x, panels)
    rng = np.random.default_rng(41811)
    metrics, contrasts, stops, counts, adjusted = [], [], [], [], []
    for w, label in [(288, 'C'), (224, 'B')]:
        event = data[:, 0, 1] == w
        sub = data[event & hit]
        group = panels[event & hit] - 124
        print(label, len(sub), 'crossings')
        mse = sub[:, :4, 3]/250
        rm = np.sqrt(mse)
        oracle = np.where(eligible[x[:, 5] == w], sub[:, 4:, 3], np.inf).min(axis=1)
        regret = rm - np.sqrt(oracle[:, None]/250)
        harm = np.maximum(rm-rm[:, :1], 0)
        assert np.all(regret >= 0)
        for unit, groups in [('stream', None), ('panel', group)]:
            draws = bootstrap(regret, harm, mse, groups, rng)
            endpoints = ['regret', 'es95_regret', 'pooled_rmse', 'es95_harm', 'above16_pct']
            for i, j in PAIRS:
                diff = draws[:, :, i] - draws[:, :, j]
                for h, metric in enumerate(endpoints):
                    v = diff[:, h]
                    contrasts.append([label, unit, ARMS[i], ARMS[j], metric, v[0],
                                      *np.percentile(v[1:], [2.5, 97.5]), len(v)-1])
            if unit == 'panel':
                continue
            if label == 'C':
                family = [(i, j, h) for i, j in PAIRS[:4] for h in (0, 1)]
                v = np.column_stack([draws[:, h, i]-draws[:, h, j] for i, j, h in family])
                sd = v[1:].std(axis=0, ddof=1)
                z = (v[1:]-v[0])/np.where(sd > 0, sd, 1)
                critical = np.quantile(np.abs(z).max(axis=1), 0.95)
                for (i, j, h), point, radius in zip(family, v[0], sd*critical):
                    adjusted.append([ARMS[i], ARMS[j], endpoints[h], point, point-radius, point+radius])
            for k, name in enumerate(ARMS):
                t = np.full(len(sub), 16) if k == 0 else sub[:, k, 2]
                stops.append([label, name, *np.bincount(t-10, minlength=7)])
                metrics.append([label, name, len(sub), *draws[0, :, k],
                                np.quantile(harm[:, k], 0.99, method='inverted_cdf'),
                                harm[:, k].max(), (harm[:, k] > 16).sum(),
                                np.sqrt(data[event, k, 3].mean()/250)])
            for i, j in PAIRS:
                d = rm[:, i]-rm[:, j]
                counts.append([label, ARMS[i], ARMS[j], (d < 0).sum(), (d == 0).sum(),
                               (d > 0).sum(), -d[d < 0].sum(), d[d > 0].sum()])
    save('metrics', 'event arm n regret es95_regret pooled_rmse es95_harm above16_pct p99_harm max_harm above16_n all_pooled', metrics)
    save('contrasts', 'event unit policy ref metric delta lo hi usable', contrasts)
    save('simultaneous', 'policy ref metric delta lo hi', adjusted)
    save('stops', 'event arm t10 t11 t12 t13 t14 t15 t16', stops)
    save('counts', 'event policy ref wins ties losses saved lost', counts)


if __name__ == '__main__':
    if '--speed' not in sys.argv:
        check_blocks(188)
        estimate(*held(124, ARMS, MANIFEST))
    if '--held' not in sys.argv:
        speed((124, 145, 166, 187), ARMS, MANIFEST)
