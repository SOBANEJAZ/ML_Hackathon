from __future__ import annotations

import io
import json
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.clean import load_static_tables
from src.predict import run_inference
from src.simulator import replay_station_day

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"
RUNS_DIR = Path(tempfile.gettempdir()) / "feeder24_mvp_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_TEST_DIR = Path("/home/soban/Projects/hackathon/Start/data/test")

app = FastAPI(title="FEEDER-24 LDC Control Room", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory registry of completed live inference runs
RUN_CACHE: Dict[str, dict] = {}


def _model_bundle_size_mb() -> float:
    total = 0
    for fn in ["task_a_bundle.joblib", "task_b_bundle.joblib", "task_c_config.json"]:
        p = MODEL_DIR / fn
        if p.exists():
            total += p.stat().st_size
    gpu_dir = MODEL_DIR / "gpu"
    if gpu_dir.is_dir():
        for fp in gpu_dir.iterdir():
            if fp.is_file() and not fp.name.endswith("_oof.npz"):
                total += fp.stat().st_size
    return round(total / (1024 * 1024), 2)


def _load_run_payload(run_id: str, input_dir: Path, output_dir: Path, summary: dict) -> dict:
    s_root = None
    for cand in [input_dir, input_dir.parent, MODEL_DIR]:
        if (cand / "feeders.csv").exists() and (cand / "calendar.csv").exists():
            s_root = cand
            break
    feeders, _ = load_static_tables(s_root)

    ta_rows = pd.read_csv(input_dir / "task_a_rows.csv")
    tb_rows = pd.read_csv(input_dir / "task_b_rows.csv")
    supply = pd.read_csv(input_dir / "station_supply.csv")
    sub_a = pd.read_csv(output_dir / "submission_a.csv")
    sub_b = pd.read_csv(output_dir / "submission_b.csv")
    sub_c = pd.read_csv(output_dir / "submission_c.csv")

    a_df = ta_rows.merge(sub_a, on="row_id", how="left").merge(feeders, on="feeder_id", how="left")
    bc_df = (
        tb_rows.merge(sub_b, on="row_id", how="left")
        .merge(sub_c, on="row_id", how="left")
        .merge(feeders, on="feeder_id", how="left")
    )

    windows = (
        tb_rows[["window_id", "date"]]
        .drop_duplicates()
        .sort_values("window_id")
        .to_dict(orient="records")
    )
    stations = sorted(feeders["grid_station"].unique().tolist())

    # Pre-index station-window data for instant switching in the Control Room UI
    station_views: Dict[str, dict] = {}
    for (wid, gs), g in bc_df.groupby(["window_id", "grid_station"]):
        dt_str = str(g["date"].iloc[0])
        fids = (
            g[["feeder_id", "critical", "priority_weight", "category", "capacity_mw", "transformer_age_years", "loss_band"]]
            .drop_duplicates("feeder_id")
            .sort_values(["critical", "priority_weight", "feeder_id"], ascending=[False, False, True])
        )
        fid_list = fids["feeder_id"].tolist()

        piv_d = g.pivot(index="feeder_id", columns="hour", values="demand_mw").reindex(index=fid_list, columns=range(24)).fillna(0.0)
        piv_s = g.pivot(index="feeder_id", columns="hour", values="shed").reindex(index=fid_list, columns=range(24)).fillna(0).astype(int)

        sup_g = supply[(supply["window_id"] == wid) & (supply["grid_station"] == gs)].sort_values("hour")
        avail_h = sup_g["available_mw"].to_numpy(dtype=np.float64)

        d_fh = piv_d.to_numpy(dtype=np.float64)
        s_fh = piv_s.to_numpy(dtype=np.int8)
        prio_f = fids["priority_weight"].to_numpy(dtype=np.float64)
        crit_f = fids["critical"].to_numpy(dtype=np.int8)

        # Compute exact pickup-adjusted net hourly load and expected cost under forecast
        k_shed = np.zeros(len(fid_list), dtype=np.int16)
        pickup_mult = np.ones_like(d_fh)
        for h in range(24):
            sh = s_fh[:, h]
            pickup_mult[:, h] = np.where((sh == 0) & (k_shed > 0), 1.0 + 0.12 * np.minimum(k_shed, 3), 1.0)
            k_shed = np.where(sh == 1, k_shed + 1, 0)

        uncontrolled_h = np.sum(d_fh, axis=0)
        net_load_h = np.sum(np.where(s_fh == 0, d_fh * pickup_mult, 0.0), axis=0)
        shed_mw_h = np.sum(np.where(s_fh == 1, d_fh, 0.0), axis=0)
        headroom_h = avail_h - net_load_h
        _, replay_bd = replay_station_day(d_fh, avail_h, prio_f, crit_f, s_fh)

        # Task A trip risk for this station-window
        ag = a_df[(a_df["window_id"] == wid) & (a_df["grid_station"] == gs)]
        risk_rows = []
        for frow in fids.itertuples(index=False):
            fid = frow.feeder_id
            f_idx = fid_list.index(fid)
            f_a = ag[ag["feeder_id"] == fid].sort_values("block")
            blocks = []
            for br in f_a.itertuples(index=False):
                b = int(br.block)
                blk_max_mw = float(np.max(d_fh[f_idx, b * 6 : (b + 1) * 6]))
                blocks.append(
                    {
                        "block": b,
                        "trip_prob": round(float(br.trip_prob), 4),
                        "trip_flag": int(br.trip_flag),
                        "peak_util": round(blk_max_mw / max(float(frow.capacity_mw), 0.1), 3),
                    }
                )
            # Compute max consecutive shed hours
            max_con = 0
            cur_con = 0
            for hv in s_fh[f_idx]:
                if hv == 1:
                    cur_con += 1
                    max_con = max(max_con, cur_con)
                else:
                    cur_con = 0

            risk_rows.append(
                {
                    "feeder_id": fid,
                    "category": frow.category,
                    "critical": int(frow.critical),
                    "priority_weight": float(frow.priority_weight),
                    "capacity_mw": round(float(frow.capacity_mw), 2),
                    "transformer_age_years": int(frow.transformer_age_years),
                    "loss_band": str(frow.loss_band),
                    "complaints_00": int(f_a["complaints_24h"].iloc[0]) if len(f_a) else 0,
                    "daily_shed_hrs": int(np.sum(s_fh[f_idx])),
                    "max_consec_shed": int(max_con),
                    "demand_h": [round(float(x), 3) for x in d_fh[f_idx]],
                    "shed_h": [int(x) for x in s_fh[f_idx]],
                    "pickup_h": [round(float(x), 2) for x in pickup_mult[f_idx]],
                    "blocks": blocks,
                    "max_trip_prob": round(max((x["trip_prob"] for x in blocks), default=0.0), 4),
                }
            )

        station_views[f"{wid}:{gs}"] = {
            "window_id": int(wid),
            "grid_station": gs,
            "date": dt_str,
            "hours": list(range(24)),
            "available_mw": [round(float(x), 3) for x in avail_h],
            "uncontrolled_mw": [round(float(x), 3) for x in uncontrolled_h],
            "net_load_mw": [round(float(x), 3) for x in net_load_h],
            "shed_mw": [round(float(x), 3) for x in shed_mw_h],
            "headroom_mw": [round(float(x), 3) for x in headroom_h],
            "deficit_hours": int(np.sum(uncontrolled_h > avail_h)),
            "min_headroom_mw": round(float(np.min(headroom_h)), 3),
            "forecast_replay": {k: round(float(v), 2) if isinstance(v, float) else int(v) for k, v in replay_bd.items()},
            "feeders": risk_rows,
        }

    # Load model metadata if present
    meta = {"model_size_mb": _model_bundle_size_mb()}
    for fn, key in [("task_a_metrics.json", "task_a_cv"), ("task_b_metrics.json", "task_b_cv"), ("task_c_config.json", "task_c_cfg")]:
        p = MODEL_DIR / fn
        if p.exists():
            with open(p) as f:
                meta[key] = json.load(f)

    return {
        "run_id": run_id,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "summary": summary,
        "meta": meta,
        "windows": windows,
        "stations": stations,
        "station_views": station_views,
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/defaults")
def get_defaults():
    return {
        "default_test_dir": str(DEFAULT_TEST_DIR) if DEFAULT_TEST_DIR.exists() else "",
        "model_dir": str(MODEL_DIR),
        "models_ready": (MODEL_DIR / "task_a_bundle.joblib").exists() and (MODEL_DIR / "task_b_bundle.joblib").exists(),
        "model_size_mb": _model_bundle_size_mb(),
    }


@app.post("/api/run-path")
def run_from_path(folder_path: str = Form(...)):
    idir = Path(folder_path).expanduser().resolve()
    if not idir.is_dir():
        raise HTTPException(status_code=400, detail=f"Folder does not exist: {idir}")
    required = ["meter_readings.csv", "shedding_log.csv", "trip_log.csv", "weather.csv", "station_supply.csv", "task_a_rows.csv", "task_b_rows.csv"]
    missing = [f for f in required if not (idir / f).exists()]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required files in folder: {missing}")

    run_id = uuid.uuid4().hex[:10]
    odir = RUNS_DIR / run_id / "out"
    try:
        summary = run_inference(idir, MODEL_DIR, odir)
        payload = _load_run_payload(run_id, idir, odir, summary)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    RUN_CACHE[run_id] = payload
    return JSONResponse(payload)


@app.post("/api/run-upload")
async def run_from_upload(files: List[UploadFile] = File(...)):
    run_id = uuid.uuid4().hex[:10]
    in_dir = RUNS_DIR / run_id / "in"
    out_dir = RUNS_DIR / run_id / "out"
    in_dir.mkdir(parents=True, exist_ok=True)

    for uf in files:
        fname = Path(uf.filename or "").name
        if not fname:
            continue
        content = await uf.read()
        if fname.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                for member in zf.namelist():
                    mname = Path(member).name
                    if mname.endswith(".csv"):
                        (in_dir / mname).write_bytes(zf.read(member))
        elif fname.endswith(".csv"):
            (in_dir / fname).write_bytes(content)

    required = ["meter_readings.csv", "shedding_log.csv", "trip_log.csv", "weather.csv", "station_supply.csv", "task_a_rows.csv", "task_b_rows.csv"]
    missing = [f for f in required if not (in_dir / f).exists()]
    if missing:
        shutil.rmtree(RUNS_DIR / run_id, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Uploaded folder/zip missing required CSVs: {missing}")

    try:
        summary = run_inference(in_dir, MODEL_DIR, out_dir)
        payload = _load_run_payload(run_id, in_dir, out_dir, summary)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    RUN_CACHE[run_id] = payload
    return JSONResponse(payload)


@app.get("/api/download/{run_id}/{filename}")
def download_submission(run_id: str, filename: str):
    if run_id not in RUN_CACHE:
        raise HTTPException(status_code=404, detail="Run not found")
    odir = Path(RUN_CACHE[run_id]["output_dir"])
    if filename == "all_submissions.zip":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fn in ["submission_a.csv", "submission_b.csv", "submission_c.csv"]:
                zf.write(odir / fn, arcname=fn)
        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="feeder24_submissions.zip"'},
        )
    if filename not in {"submission_a.csv", "submission_b.csv", "submission_c.csv"}:
        raise HTTPException(status_code=400, detail="Invalid file requested")
    fp = odir / filename
    if not fp.exists():
        raise HTTPException(status_code=404, detail="Submission file missing")
    return FileResponse(path=str(fp), filename=filename, media_type="text/csv")
