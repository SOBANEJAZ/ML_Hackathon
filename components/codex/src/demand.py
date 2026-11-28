"""Robust hourly demand curves with a seven-day adjustment for feeder changes."""

import warnings

import numpy as np

from .inputs import feeder_values


def nanmedian(x, axis):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def design(data, catalog):
    temp, humidity, wind, rain, cloud = data.weather.T
    d = len(data.days)
    weekdays = np.repeat([day.weekday() for day in data.days], 24)
    phase = np.repeat([2 * np.pi * (day.timetuple().tm_yday - 1) / 365.25 for day in data.days], 24)
    flags = np.repeat([catalog["calendar"].get(day.isoformat(), [0, 0]) for day in data.days], 24, axis=0)
    warm = np.maximum(temp - 24, 0) / 10
    weekend = weekdays >= 5
    return np.column_stack((
        np.ones(d * 24), (temp - 24) / 10, warm, np.maximum(temp - 32, 0) / 10,
        np.maximum(14 - temp, 0) / 10, (humidity - 50) / 30, (cloud - 30) / 40,
        np.log1p(np.maximum(rain, 0)), (wind - 10) / 15,
        np.repeat(temp.reshape(d, 24).mean(axis=1) - 24, 24) / 10,
        np.sin(phase), np.cos(phase), warm * weekend,
        *((weekdays == j) for j in range(1, 7)), flags[:, 0], flags[:, 1],
        warm * np.sin(phase), warm * flags[:, 1],
    ))


def robust_curve(x, y, prior, penalty):
    ok = np.isfinite(y)
    if np.count_nonzero(ok) < 4:
        return prior.copy()
    x, y = x[ok], y[ok]
    weight = np.ones(len(y))
    for step in range(3):
        weighted = x.T * weight
        gram = weighted @ x
        gram.flat[::len(prior) + 1] += penalty
        beta = np.linalg.solve(gram, weighted @ y + penalty * prior)
        if step < 2:
            residual = np.abs(y - x @ beta)
            scale = max(0.022, 1.65 * np.median(residual))
            weight = np.minimum(1, 1.8 * scale / np.maximum(1e-7, residual))
    return beta


def fit_demand(data, catalog, end_day):
    x = design(data, catalog).reshape(len(data.days), 24, -1)[:end_day]
    capacities = feeder_values(catalog, "capacity_mw")
    clean = data.clean_load().reshape(len(data.days), 24, -1)[:end_day] / capacities
    cats = feeder_values(catalog, "category", str)
    coefficients = np.zeros((24, len(cats), x.shape[-1]))
    penalty = np.full(x.shape[-1], 1.5)
    penalty[0] = 0.4
    for cat in np.unique(cats):
        members = np.flatnonzero(cats == cat)
        pooled = nanmedian(clean[:, :, members], axis=2)
        for h in range(24):
            center = robust_curve(x[:, h], pooled[:, h], np.zeros(x.shape[-1]), penalty * 0.25)
            for f in members:
                coefficients[h, f] = robust_curve(x[:, h], clean[:, h, f], center, penalty)
    return coefficients


def base_forecast(data, catalog, coefficients):
    x = design(data, catalog).reshape(len(data.days), 24, -1)
    per_unit = np.einsum("dhk,hfk->dhf", x, coefficients)
    return np.clip(per_unit, 0.015, 2.5) * feeder_values(catalog, "capacity_mw")


def recent_corrections(data, base, target_indices):
    clean = data.clean_load().reshape(base.shape)
    ratio = np.clip(np.log(np.maximum(clean, 0.01) / base), -1.4, 1.0)
    corrections = np.zeros((len(target_indices), *base.shape[1:]))
    for out, d in enumerate(target_indices):
        first = max(0, d - 7)
        past = ratio[first:d]
        if not len(past):
            continue
        if first:
            past = past.copy()
            boundary = data.first_window_load(24 * first)
            past[0, 0] = np.clip(np.log(np.maximum(boundary, 0.01) / base[first, 0]), -1.4, 1.0)
        global_shift = np.nan_to_num(nanmedian(past, axis=(0, 1)))
        neighborhoods = np.stack([np.roll(past, h, axis=1) for h in (-2, -1, 0, 1, 2)])
        local_shift = nanmedian(neighborhoods, axis=(0, 1))
        n = np.isfinite(neighborhoods).sum(axis=(0, 1))
        local_weight = n / (n + 7)
        corrections[out] = global_shift + local_weight * (
            np.where(np.isfinite(local_shift), local_shift, global_shift) - global_shift)
    return corrections


def corrected(base, shifts, strength):
    return base * np.exp(strength * shifts)
