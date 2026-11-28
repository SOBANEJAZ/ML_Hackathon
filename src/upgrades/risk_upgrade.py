"""Refine six-hour trip risk using a causal feeder prior, incident history and weather."""
import bisect
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path


FEATURE_NAMES = (
    "feeder_log_odds", "block_log_odds", "trips_last_day", "trips_days_2_3",
    "trips_days_4_7", "hot_block", "rain_block", "wind_block",
    "recent_block_excess", "hot_night", "complaints",
    "sag_latest_6h", "sag_prior_18h", "fraction_low_24h",
)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def logit(p):
    p = max(0.0001, min(0.9999, float(p)))
    return math.log(p / (1.0 - p))


def logistic(x):
    return 1.0 / (1.0 + math.exp(-max(-30, min(30, x))))


class History:
    def __init__(self, weather, trips, meters):
        self.voltages = defaultdict(dict)
        self.voltage_cache = {}
        for row in meters:
            try:
                voltage = float(row["voltage_kv"])
                load = float(row["load"])
            except (ValueError, TypeError):
                continue
            if not math.isfinite(voltage) or not math.isfinite(load) or voltage < 8 or load <= 0:
                continue
            if load > 36:
                load /= 1000
            local = datetime.fromisoformat(row["ts"]) + timedelta(hours=5)
            hour = 24 * local.toordinal() + local.hour
            self.voltages[row.get("window_id", ""), row["feeder_id"]].setdefault(hour,(load,voltage))
        self.weather = defaultdict(list)
        for row in weather:
            if "window_id" in row and row.get("source") == "observed":
                continue
            try:
                values = tuple(float(row[k]) for k in ("temp_c", "rain_mm", "wind_kmh"))
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in values):
                continue
            stamp = datetime.fromisoformat(row["ts_local"])
            key = row.get("window_id", ""), stamp.date().isoformat(), stamp.hour // 6
            self.weather[key].append(values)
        self.events = defaultdict(list)
        for row in trips:
            if not row["trip_time"]:
                continue
            stamp = datetime.fromisoformat(row["trip_time"])
            self.events[row.get("window_id", ""), row["feeder_id"]].append(stamp)
        for stamps in self.events.values():
            stamps.sort()

    def voltage_features(self, window, feeder, issue):
        """Compare the last day's voltage with its load-adjusted level in the preceding six days."""
        key = window, feeder, issue
        if key in self.voltage_cache:
            return self.voltage_cache[key]
        cutoff = 24 * issue.toordinal()
        source = self.voltages.get((window, feeder), {})
        reference = [source[t] for t in range(cutoff-168,cutoff-24) if t in source]
        result = (0., 0., 0.)
        if len(reference) >= 18:
            mean_load = sum(load for load, _ in reference) / len(reference)
            mean_volt = sum(voltage for _, voltage in reference) / len(reference)
            covariance = sum((load-mean_load)*(voltage-mean_volt) for load, voltage in reference)
            variance = sum((load-mean_load)**2 for load, _ in reference)
            slope = max(-.3, min(.03, covariance / (variance + 1)))
            errors = [voltage - mean_volt - slope*(load-mean_load) for load, voltage in reference]
            scatter = max(.035, (sum(error**2 for error in errors) / len(reference))**.5)
            residuals = []
            for hour in range(cutoff-24, cutoff):
                if hour in source:
                    load, voltage = source[hour]
                    expected_voltage = mean_volt + slope*(load-mean_load)
                    sag = max(-5, min(5, (expected_voltage-voltage) / scatter))
                    residuals.append((cutoff-hour, sag))
            if len(residuals) >= 4:
                def mean_sag(start, stop):
                    values = [sag for age, sag in residuals if start < age <= stop]
                    return sum(values) / max(1, len(values))

                fraction_low = sum(sag > 1.5 for _, sag in residuals) / len(residuals)
                result = mean_sag(0, 6), mean_sag(6, 24), fraction_low
        self.voltage_cache[key] = result
        return result

    def features(self, row, priors):
        fid, block = row["feeder_id"], int(row["block"])
        window = str(row.get("window_id", ""))
        date_text = str(row["date"])[:10]
        issue = datetime.fromisoformat(date_text)
        p = priors["feeders"].get(fid, priors["global"])
        block_effect = priors["block_effect"][block]
        events = self.events.get((window,fid), ())
        i7, i3, i1, i0 = [bisect.bisect_left(events, issue-timedelta(days=d)) for d in (7,3,1,0)]
        n1,n2,n4 = i0-i1, i1-i3, i3-i7
        recent_block = sum(int(t.hour//6==block) for t in events[i7:i0])
        weather = self.weather.get((window,date_text,block), ())
        if weather:
            temp = sum(t[0] for t in weather)/len(weather)
            rain = sum(t[1] for t in weather)/len(weather)
            wind = sum(t[2] for t in weather)/len(weather)
        else:
            temp,rain,wind = 25.,0.,10.
        def intensity(n,days):
            return math.log((1+n)/(1+4*days*p))
        return [logit(p),block_effect,intensity(n1,1),intensity(n2,2),intensity(n4,4),
                max(0,temp-30)/8,math.log1p(rain)/2,max(0,wind-14)/15,
                math.log((1+recent_block)/(1+(n1+n2+n4)/4)),
                (block==0)*max(0,temp-28)/8, math.log1p(max(0., float(row.get("complaints_24h",0) or 0))),
                *self.voltage_features(window, fid, issue)]


def risk_threshold(model_name):
    """Return the frozen operating threshold for a model's refined trip probability."""
    config = json.loads(Path(__file__).with_name("risk_weights.json").read_text())
    return float(config["models"][model_name]["threshold"])


def refine_risk(test_dir, static_dir, model_name, submission_a_rows):
    """Return trip probabilities and fixed flags, preserving the submitted row order."""
    test_dir = Path(test_dir)
    config = json.loads(Path(__file__).with_name("risk_weights.json").read_text())
    history = History(
        read_csv(test_dir / "weather.csv"),
        read_csv(test_dir / "trip_log.csv"),
        read_csv(test_dir / "meter_readings.csv"),
    )
    requests = {str(r["row_id"]):r for r in read_csv(test_dir/"task_a_rows.csv")}
    if {str(r["row_id"]) for r in submission_a_rows} != set(requests) or len(submission_a_rows)!=len(requests):
        raise ValueError("Task A predictions must match the test row IDs")
    fit = config["models"][model_name]
    results = []
    for row in submission_a_rows:
        features = history.features(requests[str(row["row_id"])],config["priors"])
        values = [1., *features, logit(row["trip_prob"])]
        score = logistic(sum(x*b for x,b in zip(values,fit["weights"],strict=True)))
        results.append({"row_id":row["row_id"], "trip_prob":round(score,8),
                        "trip_flag":int(score>=fit["threshold"])})
    return results
