"""Forecast uncensored load from weather-adjusted hourly meter histories."""
from __future__ import annotations

import csv
import warnings
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np


WEATHER = ("temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct")
ARTIFACT = Path(__file__).with_name("demand_coefficients.npz")
WEATHER_DEFAULT = (24., 55., 9., 0., 25.)


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def metadata(folder):
    folder = Path(folder)
    feeders = sorted(read_rows(folder/"feeders.csv"), key=lambda r: r["feeder_id"])
    cal = {r["date"]: (int(r["is_holiday"]),int(r["ramadan"])) for r in read_rows(folder/"calendar.csv")}
    return feeders, cal


def hour_index(raw, first):
    stamp = datetime.fromisoformat(raw)
    return (stamp.date().toordinal()-first)*24 + stamp.hour


def clean_history(files, feeders, start, days):
    n = len(feeders)
    index = {r["feeder_id"]: i for i,r in enumerate(feeders)}
    cap = np.array([float(r["capacity_mw"]) for r in feeders])
    first = start.toordinal()
    count = days*24
    meter = np.full((count,n), np.nan)
    volts = np.full_like(meter,np.nan)
    busy = np.zeros((count,n),bool)
    duplicates = defaultdict(list)
    for r in files["meter_readings"]:
        if r["feeder_id"] not in index:
            continue
        t = hour_index(r["ts"],first)+5
        if not 0 <= t < count:
            continue
        f = index[r["feeder_id"]]
        try:
            x,v = float(r["load"]),float(r["voltage_kv"])
        except (TypeError,ValueError):
            continue
        if np.isfinite(meter[t,f]):
            if (t,f) not in duplicates:
                duplicates[t,f].append((meter[t,f],volts[t,f]))
            duplicates[t,f].append((x,v))
        else:
            meter[t,f],volts[t,f]=x,v
    for (t,f), values in duplicates.items():
        meter[t,f],volts[t,f]=np.median(values,axis=0)
    # Neighboring high readings identify low partial-hour kW readings near an outage.
    large = meter > 3*cap
    meter[large] /= 1000
    surrounded = np.zeros_like(large)
    surrounded[1:-1] = large[:-2] & large[2:]
    meter[surrounded & ~large] /= 1000

    def block(f, begin, end):
        if end <= begin:
            return
        l = max(0,begin//60)
        u = min(count, (end+59)//60 + 1)
        if l < u:
            busy[l:u,f] = True

    for r in files["shedding_log"]:
        if r["feeder_id"] not in index:
            continue
        d = datetime.strptime(r["date"],"%d/%m/%Y").date().toordinal()-first
        a,b = ([int(x) for x in r[name].split(":")] for name in ("start_time","end_time"))
        begin = d*1440 + a[0]*60 + a[1]
        end = d*1440 + b[0]*60 + b[1]
        block(index[r["feeder_id"]],begin,end+(1440 if end<begin else 0))
    for r in files["trip_log"]:
        if not r.get("restored_time") or r["feeder_id"] not in index:
            continue
        a,b = (datetime.fromisoformat(r[name]) for name in ("trip_time","restored_time"))
        begin = (a.date().toordinal()-first)*1440+a.hour*60+a.minute
        end = (b.date().toordinal()-first)*1440+b.hour*60+b.minute
        block(index[r["feeder_id"]],begin,end)
    valid = ~busy & (volts>8) & (meter>.025*cap) & (meter<1.55*cap)
    ratios = np.where(valid,meter/cap,np.nan).reshape(days,24,n)
    weather = np.full((count,5),np.nan)
    for r in files["weather"]:
        i = hour_index(r["ts_local"],first)
        if 0 <= i < count:
            for j,k in enumerate(WEATHER):
                try: weather[i,j]=float(r[k])
                except (TypeError,ValueError): pass
    for j,fallback in enumerate(WEATHER_DEFAULT):
        good = np.flatnonzero(np.isfinite(weather[:,j]))
        if len(good):
            weather[:,j] = np.interp(np.arange(count),good,weather[good,j])
        else:
            weather[:,j] = fallback
    return ratios, weather.reshape(days,24,5)


def design(dates,weather,cal):
    d = len(dates)
    weekday = np.array([x.weekday() for x in dates])
    phase = np.array([x.timetuple().tm_yday for x in dates])*2*np.pi/365.25
    event = np.array([cal.get(x.isoformat(),(0,0)) for x in dates])
    temp,hum,wind,rain,cloud = weather.transpose(2,0,1)
    daytemp = temp.mean(axis=1)
    dayavg = np.broadcast_to(daytemp[:,None],(d,24))
    def repeat(x): return np.broadcast_to(x[:,None],(d,24))
    warm = np.maximum(0,temp-23)/10
    independent = [np.ones_like(temp), repeat(np.sin(phase)), repeat(np.cos(phase)),
                   repeat(np.sin(2*phase)), repeat(np.cos(2*phase)),repeat((weekday>=5).astype(float)),
                   *[repeat((weekday==k).astype(float)) for k in range(1,7)],
                   repeat(event[:,0]),repeat(event[:,1])]
    weather_terms = [(temp-23)/10,warm,np.maximum(0,temp-32)/10,np.maximum(0,14-temp)/10,
                     (dayavg-23)/10,np.maximum(0,dayavg-23)/10,(hum-50)/30,(wind-10)/20,
                     np.log1p(np.maximum(0,rain)),(cloud-30)/50,warm*repeat(weekday>=5),
                     warm*(hum-50)/30]
    return np.stack(independent+weather_terms,axis=-1)


def expected(features,coeff):
    return np.clip(np.einsum("dhv,hfv->dhf",features,coeff),-3.5,.5)


def smooth_center(values,weights):
    """Column-wise bounded-influence mean initialized by a weighted median."""
    good = np.isfinite(values)
    w = good * np.broadcast_to(weights, values.shape)
    vals = np.where(good,values,0)
    order = np.argsort(vals,axis=0)
    sw = np.take_along_axis(w,order,axis=0)
    med_idx = (np.cumsum(sw,axis=0) < .5*np.sum(sw,axis=0)).sum(axis=0)
    med = np.take_along_axis(np.take_along_axis(vals,order,axis=0),med_idx[None],axis=0)[0]
    wr = w / np.maximum(1,abs(vals-med)/.09)
    return np.sum(wr*vals,axis=0)/np.maximum(np.sum(wr,axis=0),1e-7)


def weekday_agreement(x, log_observed, coefficients, dates):
    """Estimate transfer of learned weekday contrasts from data before forecast issue."""
    reference = expected(x, coefficients)[:7]
    common = x.copy()
    common[:, :, 5:12] = 0
    no_weekday = expected(common, coefficients)[:7]
    calendar_effect = reference - no_weekday
    unexplained = log_observed - no_weekday
    weekend = np.array([d.weekday() >= 5 for d in dates[:7]])
    numerator, denominator = 2., 3.
    for which in (False, True):
        residual = unexplained[weekend == which]
        good = np.isfinite(residual)
        effect = np.where(good, calendar_effect[weekend == which], 0.)
        count = np.maximum(1, good.sum(axis=0))
        residual = np.where(good, residual - np.nansum(residual,axis=0)/count, 0.)
        effect = np.where(good, effect - np.sum(effect,axis=0)/count, 0.)
        numerator += np.sum(np.clip(residual, -.85, .85)*effect)
        denominator += np.sum(effect**2)
    return float(np.clip(numerator/denominator, 0., 1.))


def _forecast(ratios, weather, dates, cal, coefficients, cap, categories, thermal):
    x = design(dates, weather, cal)
    observed = np.log(np.maximum(ratios[:7], 1e-6))
    transfer = weekday_agreement(x, observed, coefficients, dates)
    x[:, :, 5:12] *= transfer
    x[:, :, 12:14] *= .25 + .75*transfer
    normal = x[:7, :, 14:].mean(axis=0)
    x[:, :, 14:] = normal + (.30+.70*transfer)*(x[:, :, 14:]-normal)
    curve = expected(x, coefficients)
    cooling = np.maximum(weather[:, :, 0]-22., 0.)
    curve += .50*(1-transfer)*(cooling - cooling[:7].mean(axis=0))[:, :, None]*thermal
    residual = observed - curve[:7]
    age = .89**np.arange(6,-1,-1)
    n_feeders = len(cap)
    center = smooth_center(residual.reshape(-1,n_feeders),np.repeat(age,24)[:,None])
    hourly = np.empty((24,n_feeders))
    neighbors = (np.arange(24)[:,None] + np.arange(-1,2)) % 24
    weights = (age[:,None]*np.array([.4,1.,.4])).reshape(-1,1)
    for h, adjacent in enumerate(neighbors):
        samples = residual[:,adjacent,:].reshape(-1,n_feeders)
        count = (np.isfinite(samples)*weights).sum(axis=0)
        local = smooth_center(samples,weights)
        hourly[h] = (count*local + 1.2*center)/(count+1.2)

    # Estimate a separate weekday/weekend adjustment from comparable recent days.
    # Feeders in the same category share information when interruptions hide hours.
    deviations = residual - hourly
    deviations = np.where(abs(deviations)<.95,deviations,np.nan)
    use = np.array([(d.weekday()>=5)==(dates[-1].weekday()>=5) for d in dates[:7]])
    neighborhoods = (np.arange(24)[:,None]+np.arange(-2,3))%24
    shift = np.zeros_like(hourly)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="All-NaN slice",category=RuntimeWarning)
        for cat in np.unique(categories):
            members = np.flatnonzero(categories == cat)
            values = deviations[use][:,:,members][:,neighborhoods,:]
            typical = np.nan_to_num(np.nanmedian(values,axis=(0,2)))
            pooled = np.nan_to_num(np.nanmedian(values,axis=(0,2,3)))[:,None]
            count = np.isfinite(values).sum(axis=(0,2))
            shift[:,members] = (count*typical+4*pooled)/(count+4)
        trend = np.nan_to_num(np.nanmedian(deviations[-2:].reshape(-1,n_feeders),axis=0))
    prediction = np.exp(curve[-1]+hourly+.85*shift+.12*trend)*cap
    return np.clip(prediction, .02*cap, 1.65*cap), transfer


def candidate_forecasts(test_dir,static_dir,with_agreement=False):
    path = Path(test_dir)
    feeders,cal = metadata(static_dir)
    with np.load(ARTIFACT,allow_pickle=False) as artifact:
        coeff = artifact["coefficients"]
        ids = list(artifact["feeders"])
        thermal = artifact["thermal"]
    feeders = [r for r in feeders if r["feeder_id"] in ids]
    if not feeders:
        missing=(np.nan,0.) if with_agreement else np.nan
        return {r["row_id"]:missing for r in read_rows(path/"task_b_rows.csv")}
    selection = [ids.index(r["feeder_id"]) for r in feeders]
    coeff=coeff[:,selection]
    thermal=thermal[selection]
    categories=np.array([r["category"] for r in feeders])
    cap=np.array([float(r["capacity_mw"]) for r in feeders])
    idx={r["feeder_id"]:i for i,r in enumerate(feeders)}
    groups=defaultdict(lambda: defaultdict(list))
    for key in ("meter_readings","weather","trip_log","shedding_log","task_b_rows"):
        for row in read_rows(path/(key+".csv")):
            groups[str(row["window_id"])][key].append(row)
    out={}
    for window,files in groups.items():
        if not files["task_b_rows"]:continue
        target=date.fromisoformat(files["task_b_rows"][0]["date"])
        dates=[target-timedelta(days=d) for d in range(7,-1,-1)]
        ratios,weather=clean_history(files,feeders,dates[0],8)
        usable=np.isfinite(ratios[:7]).sum(axis=(0,1)) >= 12
        if not usable.any():
            missing=(np.nan,0.) if with_agreement else np.nan
            out.update((r["row_id"],missing) for r in files["task_b_rows"])
            continue
        pred,agreement=_forecast(ratios,weather,dates,cal,coeff,cap,categories,thermal)
        for r in files["task_b_rows"]:
            feeder=idx.get(r["feeder_id"])
            value=pred[int(r["hour"]),feeder] if feeder is not None and usable[feeder] else np.nan
            out[str(r["row_id"])]=(value,agreement) if with_agreement else value
    return out


def refine_demand(test_dir, static_dir, model_name, submission_b_rows):
    """Return demand predictions in input row order, preserving each row ID."""
    if model_name != "agy":
        raise ValueError("This release uses the AGY demand correction")
    weak, strong = .18, .75
    candidates=candidate_forecasts(test_dir,static_dir,with_agreement=True)
    output=[]
    for row in submission_b_rows:
        value, agreement=candidates[str(row["row_id"])]
        native_weight=weak+(strong-weak)*agreement
        native=float(row["demand_mw"])
        if np.isfinite(value):
            load=round(native_weight*native+(1-native_weight)*value,6)
        else:
            load=native
        output.append({"row_id":row["row_id"],"demand_mw":load})
    return output
