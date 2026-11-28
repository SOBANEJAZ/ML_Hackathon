"""Forecast inputs available by midnight for the two pooled tree models."""

import numpy as np

from .demand import design, nanmedian
from .inputs import feeder_values


def stack_fields(fields, shape):
    return np.stack([np.broadcast_to(field, shape) for field in fields], axis=-1).astype(np.float32)


def demand_features(data, catalog, indices):
    n = len(catalog["feeders"])
    capacity = feeder_values(catalog, "capacity_mw")
    category = feeder_values(catalog, "category", str)
    station = feeder_values(catalog, "grid_station", str)
    clean = data.clean_load().reshape(-1, 24, n) / capacity
    weather = design(data, catalog).reshape(len(data.days), 24, -1)
    hour = np.arange(24)[:, None]
    static = [hour, np.sin(hour * np.pi / 12), np.cos(hour * np.pi / 12), capacity,
              np.arange(n), feeder_values(catalog, "transformer_age_years"),
              feeder_values(catalog, "critical"), feeder_values(catalog, "priority_weight"),
              *(category == c for c in np.unique(category)), *(station == s for s in np.unique(station))]
    result = []
    for d in indices:
        first = max(0, d - 7)
        past = clean[first:d]
        if len(past):
            if first:
                past = past.copy()
                past[0, 0] = data.first_window_load(24 * first) / capacity
            history = [past[-1], nanmedian(past[-3:], axis=0), nanmedian(past, axis=0),
                       np.isfinite(past).sum(axis=0), nanmedian(past, axis=(0, 1))]
        else:
            missing = np.full((24, n), np.nan)
            history = [missing, missing, missing, np.zeros_like(missing), missing]
        result.append(stack_fields([*static, *weather[d].T[:, :, None],
                                    *(np.nan_to_num(v, nan=-1.0) for v in history)], (24, n)))
    return np.asarray(result)


def trip_features(data, catalog, curves, baseline_features, indices):
    capacity = feeder_values(catalog, "capacity_mw")
    station = feeder_values(catalog, "grid_station", str)
    loading = data.clean_load() / capacity
    residual = np.where(np.isfinite(loading), data.voltage - curves[:, 0] - curves[:, 1] * loading, np.nan)
    weather = data.weather.reshape(-1, 4, 6, data.weather.shape[1]).mean(2)
    result = []
    for d in indices:
        hour = d * 24
        past = weather[max(0, d - 7):d]
        contrast = weather[d] - past.mean(0) if len(past) else np.zeros_like(weather[d])
        recent = residual[max(0, hour - 12):hour]
        first = max(0, hour - 168)
        older = residual[first:max(0, hour - 12)]
        if first:
            older = older.copy()
            boundary = data.first_window_load(first) / capacity
            older[0] = data.voltage[first] - curves[:, 0] - curves[:, 1] * boundary
        delta = np.zeros(len(capacity))
        if len(recent) and len(older):
            delta = np.nan_to_num(nanmedian(recent, axis=0) - nanmedian(older, axis=0))
        fields = [delta, np.isfinite(recent).sum(axis=0), *contrast.T[:, :, None]]
        for length in (6, 72):
            own = data.trips[max(0, hour - length):hour].sum(axis=0)
            peer = np.empty_like(own)
            for s in np.unique(station):
                f = station == s
                peer[f] = own[f].sum() - own[f]
            fields.append(peer)
        result.append(stack_fields(fields, (4, len(capacity))))
    return np.concatenate((baseline_features, np.asarray(result)), axis=-1)


def blend_demand(baseline, predicted_ratio, capacity, weight):
    candidate = np.clip(predicted_ratio, 0.015, 2.5) * capacity
    return (1 - weight) * baseline + weight * candidate
