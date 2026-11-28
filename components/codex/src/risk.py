"""Midnight trip-risk features and a compact binomial gradient-boosted model."""

import numpy as np

from .demand import nanmedian
from .inputs import feeder_values


def voltage_curves(data, catalog, end_day):
    load = data.clean_load()[:24 * end_day] / feeder_values(catalog, "capacity_mw")
    curves = []
    for f in range(load.shape[1]):
        ok = np.isfinite(load[:, f])
        if ok.sum() < 20:
            curves.append([11, -0.4])
            continue
        x = np.column_stack((np.ones(ok.sum()), load[ok, f]))
        y = data.voltage[:24 * end_day, f][ok]
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        good = np.abs(y - x @ beta) <= 0.15
        if good.sum() >= 20:
            beta = np.linalg.lstsq(x[good], y[good], rcond=None)[0]
        curves.append(beta)
    return np.array(curves)


def risk_features(data, catalog, base, curves, indices):
    capacities = feeder_values(catalog, "capacity_mw")
    age = feeder_values(catalog, "transformer_age_years")
    loss = np.array([ord(r["loss_band"][0]) - ord("A") for r in catalog["feeders"]])
    categories = feeder_values(catalog, "category", str)
    stations = feeder_values(catalog, "grid_station", str)
    critical = feeder_values(catalog, "critical")
    load = data.clean_load() / capacities
    voltage = np.where(np.isfinite(load), data.voltage - curves[:, 0] - curves[:, 1] * load, np.nan)
    n = len(capacities)
    feats = []
    for d in indices:
        hour = 24 * d
        day = data.days[d]
        block = np.arange(4)[:, None]
        block_weather = data.weather[hour:hour + 24].reshape(4, 6, -1)
        temp, humidity, wind, rain, cloud = np.moveaxis(block_weather, 2, 0)
        curve = (base[d] / capacities).reshape(4, 6, n)
        phase = 2 * np.pi * day.timetuple().tm_yday / 365.25
        values = [capacities, age, loss, critical, *(categories == c for c in
                  ("industrial", "residential", "mixed")), block, block == 0, block == 3,
                  day.weekday() >= 5, np.sin(phase), np.cos(phase),
                  *catalog["calendar"].get(day.isoformat(), [0, 0]),
                  temp.mean(1)[:, None], temp.max(1)[:, None], humidity.mean(1)[:, None],
                  wind.max(1)[:, None], wind.mean(1)[:, None], rain.sum(1)[:, None],
                  rain.max(1)[:, None], cloud.mean(1)[:, None], temp.max(), wind.max(),
                  rain.sum(), curve.mean(1), curve.max(1)]
        past = data.trips[max(0, hour - 168):hour]
        for length in (6, 24, 48, 72, 168):
            values.append(past[-length:].sum(axis=0))
        recent = past[-24:].sum(axis=0)
        station_counts = np.zeros(n)
        for station in np.unique(stations):
            members = stations == station
            station_counts[members] = recent[members].sum() - recent[members]
        age_last = np.min(np.where(past[::-1] > 0, np.arange(len(past))[:, None] + 1, 169),
                          axis=0, initial=169)
        values.extend([station_counts, age_last])
        for length in (12, 24, 72, 168):
            start = max(0, hour - length)
            v, loading = voltage[start:hour], load[start:hour]
            if len(v):
                if length == 168 and start > 0:
                    loading, v = loading.copy(), v.copy()
                    loading[0] = data.first_window_load(start) / capacities
                    v[0] = data.voltage[start] - curves[:, 0] - curves[:, 1] * loading[0]
                low = np.min(np.where(np.isfinite(v), v, np.inf), axis=0)
                low[~np.isfinite(low)] = 0
                med = np.nan_to_num(nanmedian(v, axis=0))
                peak_load = np.max(np.where(np.isfinite(loading), loading, 0), axis=0)
                low_fraction = (v < -0.10).sum(axis=0) / np.maximum(1, np.isfinite(v).sum(axis=0))
                stats = (med, low, low_fraction, peak_load, np.mean(data.outage[start:hour], axis=0))
            else:
                stats = (np.zeros(n),) * 5
            values.extend(stats)
        feats.append(np.stack([np.broadcast_to(v, (4, n)) for v in values], axis=-1))
    return np.asarray(feats, dtype=np.float32)


def logistic(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def tree_output(tree, x):
    if len(tree) == 1:
        return tree[0]
    j, cut, left, right = tree
    return np.where(x[:, j] <= cut, tree_output(left, x), tree_output(right, x))


def predict_risk(model, x):
    shape = x.shape[:-1]
    x = x.reshape(-1, x.shape[-1])
    logits = np.full(len(x), model["bias"])
    for tree in model["trees"]:
        logits += tree_output(tree, x)
    return logistic(logits).reshape(shape)


def fit_risk(x, y, iterations=85):
    x = x.reshape(-1, x.shape[-1])
    y = y.ravel()
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    prevalence = float(np.clip(y.mean(), 0.0001, 0.9999))
    model = {"bias": float(np.log(prevalence / (1 - prevalence))), "trees": []}
    cuts = []
    bins = []
    levels = np.unique(np.r_[np.linspace(0.025, 0.975, 31), 0.005, 0.01, 0.99, 0.995])
    for col in x.T:
        entries = np.unique(col)
        edge = (entries[1:] + entries[:-1]) / 2 if len(entries) < 40 else np.unique(np.quantile(col, levels))
        edge = edge[edge < entries[-1]]
        cuts.append(edge)
        bins.append(np.searchsorted(edge, col, side="left").astype(np.uint8))
    logits = np.full(len(y), model["bias"])
    rng = np.random.default_rng(8024)
    usable = np.array([j for j, edge in enumerate(cuts) if len(edge)])

    for _ in range(iterations):
        p = logistic(logits)
        gradient, hessian = y - p, p * (1 - p)
        features = rng.choice(usable, max(1, round(len(usable) * 0.8)), replace=False)

        def grow(ix, depth):
            g, h = gradient[ix], hessian[ix]
            g0, h0 = g.sum(), h.sum()
            leaf = [float(0.095 * np.clip(g0 / (h0 + 5), -2, 2))]
            if depth == 3 or len(ix) < 180:
                return leaf
            best_gain, best = 1.0, None
            parent_gain = g0 ** 2 / (h0 + 5)
            for j in features:
                code = bins[j][ix]
                size = len(cuts[j]) + 1
                gl = np.bincount(code, weights=g, minlength=size).cumsum()[:-1]
                hl = np.bincount(code, weights=h, minlength=size).cumsum()[:-1]
                gain = gl ** 2 / (hl + 5) + (g0 - gl) ** 2 / (h0 - hl + 5) - parent_gain
                gain[(hl < 5) | (h0 - hl < 5)] = -np.inf
                b = int(np.argmax(gain))
                if gain[b] > best_gain:
                    best_gain, best = gain[b], (j, b)
            if best is None:
                return leaf
            j, b = best
            left = bins[j][ix] <= b
            return [int(j), float(cuts[j][b]), grow(ix[left], depth + 1), grow(ix[~left], depth + 1)]

        sample = np.flatnonzero(rng.random(len(y)) < 0.78)
        tree = grow(sample, 0)
        model["trees"].append(tree)
        logits += tree_output(tree, x)
    return model


def classification_scores(probability, labels, cut):
    mask = np.isfinite(labels)
    p, y = probability[mask], labels[mask].astype(bool)
    if not np.any(y) or np.all(y):
        raise ValueError("Trip validation needs both positive and negative labels")
    order = np.argsort(p)
    _, starts, counts = np.unique(p[order], return_index=True, return_counts=True)
    ranks = np.repeat(starts + (counts + 1) / 2, counts)
    positives = int(y.sum())
    auc = (ranks[y[order]].sum() - positives * (positives + 1) / 2) / (positives * (~y).sum())
    flagged = p >= cut
    tp = int((flagged & y).sum())
    return {"rows": len(y), "positive": positives, "auc": float(auc),
            "f1": 2 * tp / max(1, flagged.sum() + positives),
            "precision": tp / max(1, flagged.sum()), "recall": tp / positives}
