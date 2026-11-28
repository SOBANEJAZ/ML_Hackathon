"""Fit the trip-risk correction from the organizer's training set and frozen development outputs."""
import argparse
from collections import defaultdict
import io
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import f1_score, roc_auc_score

if __package__:
    from .risk_upgrade import History, read_csv, logit
else:
    from risk_upgrade import History, read_csv, logit


SUITES = ("seasonal", "meter_disruptions", "tight_supply")


class Rates:
    def __init__(self):
        self.feeder = defaultdict(lambda:[0,0])
        self.block = [[0,0] for _ in range(4)]

    def add(self, rows):
        for r in rows:
            for rates in (self.feeder[r["feeder_id"]],self.block[int(r["block"])]):
                rates[0] += int(r["trip"])
                rates[1] += 1

    def priors(self):
        total = sum(n for _,n in self.block)
        base = (sum(x for x,_ in self.block)+1)/(total+20)
        return {"global":base,"feeders":{f:(x+110*base)/(n+110) for f,(x,n) in self.feeder.items()},
                "block_effect":[logit((x+100*base)/(n+100))-logit(base) for x,n in self.block]}


def real_rows(data):
    hist = History(read_csv(data/"train/weather.csv"),read_csv(data/"train/trip_log.csv"), read_csv(data/"train/meter_readings.csv"))
    by_date = defaultdict(list)
    for r in read_csv(data/"train/task_a_labels.csv"):
        by_date[r["date"]].append(r)
    rates = Rates()
    data_x,data_y,dates,keys = [],[],[],[]
    prev_last = {}
    for d,records in sorted(by_date.items()):
        priors = rates.priors()
        day_last = {}
        for r in records:
            if r["block"]=="3":
                day_last[r["feeder_id"]] = r["complaints_24h"]
            if d<"2025-05-01" or r["feeder_id"] not in prev_last:
                continue
            feat = hist.features(dict(r, complaints_24h=prev_last[r["feeder_id"]]),priors)
            data_x.append([1.,*feat])
            data_y.append(int(r["trip"]))
            dates.append(d)
            keys.append((r["feeder_id"],d,int(r["block"])))
        prev_last = day_last
        rates.add(records)
    return np.asarray(data_x),np.asarray(data_y),np.asarray(dates),rates.priors(),keys


def fit(x, y, center, precision, source=None):
    def objective(coef):
        z = x@coef
        d = coef-center
        loss = np.logaddexp(0,z).sum()-y@z + .5*np.dot(d*precision,d)
        grad = x.T@(expit(z)-y)+precision*d
        if source is not None:
            source_x, source_y, relative_size = source
            sample_weight = relative_size * len(y) / len(source_y)
            source_z = source_x @ coef
            loss += sample_weight * (np.logaddexp(0,source_z).sum() - source_y @ source_z)
            grad += sample_weight * (source_x.T @ (expit(source_z) - source_y))
        return loss,grad
    bounds=[(None,None)]*len(center)
    out=minimize(objective,center,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":1000,"ftol":1e-12,"gtol":1e-7})
    if not out.success:
        raise RuntimeError(out.message)
    return out.x


def development(synthetic, predictions, priors):
    dates, suites, features, labels, native, flags = [], [], [], [], [], []
    with ZipFile(synthetic / "answer_keys.zip") as archive:
        for suite in SUITES:
            root = synthetic / "model_inputs" / suite / "test"
            requests = read_csv(root / "task_a_rows.csv")
            history = History(read_csv(root / "weather.csv"), read_csv(root / "trip_log.csv"),
                              read_csv(root / "meter_readings.csv"))
            truth_bytes = archive.read(f"answer_keys/{suite}/task_a_truth.csv")
            truth = {row["row_id"]: int(row["trip"])
                     for row in csv.DictReader(io.StringIO(truth_bytes.decode()))}
            native_path = predictions / "agy" / suite / "submission_a.csv"
            exported = read_csv(native_path)
            by_id = {row["row_id"]: row for row in exported}
            request_ids = [row["row_id"] for row in requests]
            if len(by_id) != len(exported) or len(set(request_ids)) != len(request_ids):
                raise ValueError(f"Duplicate development row IDs in {suite}")
            if set(by_id) != set(request_ids) or set(truth) != set(request_ids):
                raise ValueError(f"Development row IDs do not match in {suite}")
            for row in requests:
                key = row["row_id"]
                dates.append(row["date"])
                suites.append(suite)
                features.append([1., *history.features(row, priors)])
                labels.append(truth[key])
                native.append(logit(by_id[key]["trip_prob"]))
                flags.append(int(by_id[key]["trip_flag"]))
    return (np.asarray(dates), np.asarray(suites), np.asarray(features),
            np.asarray(labels), np.asarray(native), np.asarray(flags))


def choose_cutoff(y,p,suites):
    thresholds=np.arange(.06,.301,.002)
    values=[]
    for t in thresholds:
        vals = []
        for s in sorted(set(suites)):
            ix=suites==s
            for shift in (-.010,-.005,0,.005,.010):
                guess=p[ix]>=t+shift
                truth=y[ix]
                vals.append(2*np.sum(guess*truth)/max(1,np.sum(guess)+np.sum(truth)))
        values.append(np.mean(vals))
    return float(round(thresholds[np.argmax(values)],4))


def metrics(y,p,flag):
    return tuple(round(float(v),6) for v in (roc_auc_score(y,p),f1_score(y,flag)))


def original_ensemble_scores(agy_models, keys):
    """Reconstruct agy's seven-component out-of-fold risk, aligned by feeder, date and block."""
    import pandas as pd

    frame = pd.read_pickle(agy_models/"task_a_oof.pkl")
    weights = json.loads((agy_models/"task_a_metrics.json").read_text())["weights"]
    logits = np.zeros(len(frame))
    with np.load(agy_models/"gpu"/"gpu_task_a_oof.npz") as gpu:
        for name, weight in weights.items():
            if weight > 0:
                values = gpu[name] if name in gpu else frame["oof_"+name].to_numpy()
                p = np.clip(values, 1e-6, 1-1e-6)
                logits += weight*np.log(p/(1-p))
    lookup = {(f,str(d)[:10],int(b)):v for f,d,b,v in zip(frame.feeder_id,frame.date,frame.block,logits)}
    return np.asarray([lookup.get(k,np.nan) for k in keys])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "synthetic", "predictions", "weights", "diagnostics", "agy-models"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()

    real_features, real_labels, real_dates, priors, keys = real_rows(args.data)
    prior = np.zeros(real_features.shape[1])
    prior[1:3] = 1
    before_validation = real_dates < "2026-02-01"
    training_features = real_features[before_validation]
    training_labels = real_labels[before_validation]
    real_coef = fit(training_features, training_labels, prior, np.full(len(prior), 35.))
    validation_prob = expit(real_features[~before_validation] @ real_coef)
    real_cutoff = choose_cutoff(training_labels, expit(training_features @ real_coef),
                                np.zeros(before_validation.sum()))
    historical = {"n": int((~before_validation).sum()), "independent_expert":
                  metrics(real_labels[~before_validation], validation_prob, validation_prob >= real_cutoff)}

    native_real = original_ensemble_scores(args.agy_models, keys)
    real_x = np.column_stack([real_features, native_real])
    available = np.isfinite(native_real)
    real_train = before_validation & available
    real_check = (~before_validation) & available
    authentic = real_x[real_train], real_labels[real_train], .25

    dates, suites, data_x, y, native, flags = development(args.synthetic, args.predictions, priors)
    xx = np.column_stack((data_x, native))
    identity = np.zeros(xx.shape[1])
    identity[-1] = 1
    cutoff = .14

    def fit_agy(mask):
        candidate = fit(xx[mask], y[mask], identity, np.full(len(identity), 35.), source=authentic)
        return .875 * identity + .125 * candidate

    days = sorted(set(dates))
    comparisons = {}
    folds = [
        ("development_days_16_to_30", dates < days[15], (dates >= days[15]) & (dates < days[30])),
        ("development_days_31_to_45", dates < days[30], dates >= days[30]),
        *((f"leave_out_{suite}", suites != suite, suites == suite) for suite in SUITES),
    ]
    for name, train_mask, test_mask in folds:
        coef = fit_agy(train_mask)
        prob = expit(xx[test_mask] @ coef)
        comparisons[name] = {
            "baseline": metrics(y[test_mask], expit(native[test_mask]), flags[test_mask]),
            "refined": metrics(y[test_mask], prob, prob >= cutoff),
            "cutoff": cutoff,
        }
    coef = fit_agy(np.ones(len(y), dtype=bool))
    prob = expit(xx @ coef)
    comparisons["full_development_fit"] = {
        "baseline": metrics(y, expit(native), flags),
        "refined": metrics(y, prob, prob >= cutoff),
        "cutoff": cutoff,
    }
    for suite in SUITES:
        idx = suites == suite
        comparisons["fit_" + suite] = {
            "baseline": metrics(y[idx], expit(native[idx]), flags[idx]),
            "refined": metrics(y[idx], prob[idx], prob[idx] >= cutoff),
        }
    real_old = expit(real_x[real_check, -1])
    real_new = expit(real_x[real_check] @ coef)
    comparisons["source_oof_transfer_check"] = {
        "baseline": metrics(real_labels[real_check], real_old, real_old >= .1325),
        "refined": metrics(real_labels[real_check], real_new, real_new >= cutoff),
        "n": int(real_check.sum()),
    }
    candidate = (coef - .875 * identity) / .125
    comparisons["source_synthetic_tradeoff"] = {}
    for share in (0., .125, .50, 1.):
        mixed = (1 - share) * identity + share * candidate
        threshold = .1325 if share == 0 else cutoff
        real_prob = expit(real_x[real_check] @ mixed)
        dev_prob = expit(xx @ mixed)
        comparisons["source_synthetic_tradeoff"][str(share)] = {
            "source_oof": metrics(real_labels[real_check], real_prob, real_prob >= threshold),
            "development": metrics(y, dev_prob, dev_prob >= threshold),
            "threshold": threshold,
        }

    result = {"priors": priors, "models": {"agy": {"threshold": cutoff, "weights": coef.tolist()}}}
    diagnostics = {"historical_feb_june_2026": historical, "models": {"agy": comparisons}}
    args.weights.write_text(json.dumps(result, indent=2) + "\n")
    args.diagnostics.write_text(json.dumps(diagnostics, indent=2) + "\n")
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
