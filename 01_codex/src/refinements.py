"""Forecast corrections that can be reproduced from a single seven-day window."""

import numpy as np

from .challengers import demand_features, stack_fields, trip_features
from .demand import nanmedian
from .inputs import TRIP_CAUSES, feeder_values
from .portable import raw_predict
from .risk import logistic, predict_risk


def clean_week(data, daily, d):
    first = max(0, d - 7)
    past = daily[first:d]
    if first:
        past = past.copy()
        past[0, 0] = data.first_window_load(24 * first)
    return past


def adaptive_forecast(data, base, indices):
    clean = data.clean_load().reshape(base.shape)
    forecasts = []
    for d in indices:
        past = clean_week(data, clean, d)
        if not len(past):
            forecasts.append(base[d])
            continue
        first = d - len(past)
        ratios = np.clip(np.log(np.maximum(.01, past) / base[first:d]), -1.4, 1.)
        daily = nanmedian(ratios, axis=1)
        typical = np.nan_to_num(nanmedian(daily, axis=0))
        age = np.arange(len(past) - 1, -1, -1)
        recency = np.exp(-age / 3.5)
        observed = np.isfinite(daily)
        level = (np.nansum(daily * recency[:, None], axis=0) + typical) / (observed.T @ recency + 1)
        comparable = np.array([(day.weekday() >= 5) == (data.days[d].weekday() >= 5)
                               for day in data.days[first:d]])
        weight = (recency * (1 + comparable))[:, None, None]
        deviations = np.clip(ratios - daily[:, None, :], -.5, .5)
        partial = np.nansum(deviations * weight, axis=0)
        count = np.sum(np.isfinite(deviations) * weight, axis=0)
        numerator = partial + .5 * (np.roll(partial, -1, axis=0) + np.roll(partial, 1, axis=0))
        denominator = 1.5 + count + .5 * (np.roll(count, -1, axis=0) + np.roll(count, 1, axis=0))
        forecasts.append(base[d] * np.exp(level + numerator / denominator))
    return np.asarray(forecasts)


def anchored_features(data, catalog, indices):
    indices = list(indices)
    x = demand_features(data, catalog, indices)
    n = len(catalog["feeders"])
    cap = feeder_values(catalog, "capacity_mw")
    clean = data.clean_load().reshape(-1, 24, n)
    category = feeder_values(catalog, "category", str)
    groups = [np.flatnonzero(category == c) for c in np.unique(category)]
    weather = data.weather.reshape(-1, 24, 5)
    extra, anchors = [], []
    for d in indices:
        past = clean_week(data, clean, d) / cap
        if not len(past):
            past = np.full((1, 24, n), np.nan)
        median = nanmedian(past, axis=0)
        count = np.isfinite(past).sum(0)
        daily = nanmedian(past, axis=(0, 1))
        shape = np.full((24, n), .5)
        for members in groups:
            normal = past[:, :, members] / np.maximum(.05, daily[members])
            profile = np.nan_to_num(nanmedian(normal, axis=(0, 2)), nan=1.)
            typical = daily[members]
            fallback = nanmedian(typical, axis=0) if np.isfinite(typical).any() else .5
            shape[:, members] = profile[:, None] * np.where(np.isfinite(typical), typical, fallback)
        anchor = (np.nan_to_num(median) * count + 2 * shape) / (count + 2)
        prior_weather = weather[max(0, d - 7):d]
        contrast = weather[d] - (prior_weather.mean(0) if len(prior_weather) else weather[d])
        lag_one = weather[d] - weather[max(0, d - 1)]
        fields = [anchor, shape, np.nan_to_num(median - shape, nan=0.), count,
                  np.nan_to_num(past[-1] - anchor, nan=0.), np.nan_to_num(past[0] - anchor, nan=0.),
                  *contrast.T[:, :, None], *lag_one.T[:, :, None]]
        extra.append(stack_fields(fields, (24, n)))
        anchors.append(anchor)
    return np.concatenate([x, np.asarray(extra)], axis=-1), np.asarray(anchors)


def enriched_trip_features(data, catalog, base, curves, original, indices):
    indices = list(indices)
    prior = trip_features(data, catalog, curves, original, indices)
    cap = feeder_values(catalog, "capacity_mw")
    n = len(cap)
    loading = data.clean_load() / cap
    residual = np.where(np.isfinite(loading), data.voltage - curves[:, 0] - curves[:, 1] * loading, np.nan)
    weather = data.weather.reshape(-1, 4, 6, 5)
    extra = []
    for d in indices:
        h = d * 24
        fields = []
        for hours in (3, 6, 24):
            r = residual[max(0, h - hours):h]
            good = np.isfinite(r)
            minimum = np.min(np.where(good, r, np.inf), axis=0, initial=np.inf)
            fields.extend([np.where(np.isfinite(minimum), minimum, 0),
                           np.nansum(r, axis=0) / np.maximum(1, good.sum(0)), good.sum(0)])
        for hours in (24, 72, 168):
            if data.trip_causes is None:
                totals = np.zeros((n, len(TRIP_CAUSES)))
            else:
                totals = data.trip_causes[max(0, h - hours):h].sum(0)
            fields.extend(totals.T)
        typical = (base[d] / cap).reshape(4, 6, n)
        temp, humid, wind, rain, _ = np.moveaxis(weather[d], 2, 0)
        fields.extend([np.quantile(typical, .8, axis=1), typical[:, -1] - typical[:, 0],
                       (temp * humid / 100).max(1)[:, None], (rain * wind).max(1)[:, None],
                       (temp > 34).sum(1)[:, None], (wind > 22).sum(1)[:, None],
                       (rain > 0).sum(1)[:, None]])
        past = data.trips[max(0, h - 168):h]
        same_block = past.reshape(-1, 4, 6, n).sum(axis=(0, 2))
        fields.extend([same_block, np.arange(n)])
        extra.append(stack_fields(fields, (4, n)))
    return np.concatenate([prior, np.asarray(extra)], axis=-1)


def by_cause(x):
    causes = len(TRIP_CAUSES)
    shape = (*x.shape[:-1], causes)
    common = np.broadcast_to(x[..., None, :], (*shape, x.shape[-1]))
    indicators = np.broadcast_to(np.eye(causes, dtype=np.float32), (*shape, causes))
    return np.concatenate((common, indicators), axis=-1)


def cause_targets(data, labels):
    n = labels.shape[-1]
    events = data.trip_causes.reshape(len(data.days), 4, 6, n, -1).max(2).astype(float)
    events[(labels == 1) & (events.sum(-1) == 0), -1] = 1
    events[labels == 0] = 0
    events[~np.isfinite(labels)] = np.nan
    return events


def event_features(method, rich, data, catalog, base, indices):
    if method == "causes":
        return by_cause(rich)
    if method != "hourly":
        return rich
    indices = list(indices)
    d, _, n = rich.shape[:3]
    shape = (d, 4, n, 6)
    weather = data.weather.reshape(-1, 4, 6, 5)[indices]
    weather = np.moveaxis(weather, -1, 0)[:, :, :, None, :]
    load = (base[indices] / feeder_values(catalog, "capacity_mw")).reshape(d, 4, 6, n).swapaxes(2, 3)
    hours = np.arange(24).reshape(1, 4, 1, 6)
    hourly = stack_fields([hours, np.sin(hours * np.pi / 12), np.cos(hours * np.pi / 12),
                           load, *weather, weather[0] * load, weather[2] * weather[3]], shape)
    common = np.broadcast_to(rich[..., None, :], (*shape, rich.shape[-1]))
    return np.concatenate((common, hourly), axis=-1)


def event_targets(method, data, labels):
    if method == "causes":
        return cause_targets(data, labels)
    if method != "hourly":
        return labels
    events = (data.trips.reshape(len(data.days), 4, 6, -1).swapaxes(2, 3) > 0).astype(float)
    consistent = np.isfinite(labels) & (events.max(-1) == labels)
    return np.where(consistent[..., None], events, np.nan)


def trip_candidate(forest, features, method):
    p = logistic(raw_predict(forest, features))
    return 1 - np.prod(1 - p, axis=-1) if method in ("causes", "hourly") else p


def component_forecasts(data, catalog, base, curves, original, demand, meta):
    d = len(data.days) - 1
    components, forests = meta["recipe"]["components"], meta["forests"]
    trip, load = components["trip"], components["demand"]
    if trip["method"] == "baseline" or trip["blend"] < 1:
        probability = predict_risk(meta["risk"], original)[0]
    if trip["method"] != "baseline":
        enlarged = enriched_trip_features(data, catalog, base, curves, original, [d])
        x = event_features(trip["method"], enlarged, data, catalog, base, [d])
        candidate = trip_candidate(forests["trip"], x, trip["method"])[0]
        probability = candidate if trip["blend"] == 1 else (1 - trip["blend"]) * probability + trip["blend"] * candidate
    if load["method"] == "baseline":
        return probability, demand
    if load["method"] == "adaptive":
        candidate = adaptive_forecast(data, base, [d])[0]
    else:
        x, anchor = anchored_features(data, catalog, [d])
        ratio = np.clip(anchor + raw_predict(forests["demand"], x), .015, 2.5)
        candidate = ratio[0] * feeder_values(catalog, "capacity_mw")
    return probability, (1 - load["blend"]) * demand + load["blend"] * candidate
