"""Fit robust daylight, weather and calendar load curves on organizer training data."""
import argparse
import warnings
from datetime import date,timedelta
from pathlib import Path

import numpy as np

from demand_upgrade import clean_history, design, metadata, read_rows


def fit_curve(x,y,prior,penalty):
    ok=np.isfinite(y)
    if ok.sum()<4:
        return prior.copy()
    x,y=x[ok],y[ok]
    weights=np.ones(len(y))
    for _ in range(3):
        weight_x=x.T*weights
        beta=np.linalg.solve(weight_x@x+np.diag(penalty),weight_x@y+penalty*prior)
        residual=np.abs(y-x@beta)
        scale=max(.032,1.8*np.median(residual))
        weights=np.minimum(1,scale/np.maximum(.001,residual))
    return beta


def fit(feeder_rows,cal,days,ratios,wx):
    features=design(days,wx,cal)
    y=np.log(ratios)
    n=features.shape[-1]
    penalty=np.full(n,1.6)
    penalty[0]=.45
    penalty[6:12]=4
    penalty[12:14]=.90
    cats=np.array([r["category"] for r in feeder_rows])
    coeff=np.empty((24,len(cats),n))
    for cat in np.unique(cats):
        group=np.flatnonzero(cats==cat)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            pooled=np.nanmedian(y[:,:,group],axis=2)
        for h in range(24):
            center=fit_curve(features[:,h],pooled[:,h],np.zeros(n),.4*penalty)
            for i in group:
                coeff[h,i]=fit_curve(features[:,h],y[:,h,i],center,penalty)
    return coeff


def matched_temperature_response(ratios,weather,feeder_rows):
    # Compare identical feeder, hour and weekday one week apart. Restrict to
    # material temperature changes and remove exceptionally large load shifts.
    cats=np.array([r["category"] for r in feeder_rows])
    cooling=np.maximum(weather[:,:,0]-22,0)
    difference=(cooling[7:]-cooling[:-7])[:,:,None]
    result=np.zeros(len(cats))
    for cat in np.unique(cats):
        members=cats==cat
        change=np.log(ratios[7:,:,members])-np.log(ratios[:-7,:,members])
        ok=np.isfinite(change) & (abs(difference)>2) & (abs(change)<.5)
        denom=np.sum(np.where(ok,difference**2,0))
        result[members]=np.clip(np.sum(np.where(ok,change*difference,0))/max(denom,1),0,.08)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--through",type=date.fromisoformat)
    args=p.parse_args()
    f,cal=metadata(args.data)
    train=args.data/"train"
    dates=[date.fromisoformat(r["ts_local"][:10]) for r in read_rows(train/"weather.csv")]
    start,end=min(dates),max(dates)
    end=min(end,args.through or end)
    days=[start+timedelta(days=i) for i in range((end-start).days+1)]
    ratios,weather=clean_history({k:read_rows(train/(k+".csv")) for k in ("weather","meter_readings","shedding_log","trip_log")},f,start,len(days))
    coeff=fit(f,cal,days,ratios,weather)
    thermal=matched_temperature_response(ratios,weather,f)
    np.savez_compressed(args.output,coefficients=coeff,thermal=thermal,feeders=[r["feeder_id"] for r in f],through=str(end))
    print(f"Fit {len(f)} feeder curves for each of 24 hours through {end}.")

if __name__=="__main__":
    main()
