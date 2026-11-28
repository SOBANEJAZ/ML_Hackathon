import numpy as np
import pandas as pd

from src.clean import clean_meter_panel, load_static_tables


def test_v2_frozen_and_unlogged_partial_cleaning():
    ddir = "/home/soban/Projects/hackathon/Start/data"
    feeders, _ = load_static_tables(ddir)
    panel_tr, _, _, _ = clean_meter_panel(f"{ddir}/train", feeders, is_test=False)
    panel_te, _, _, _ = clean_meter_panel(f"{ddir}/test", feeders, is_test=True)

    # Check frozen meter column exists and caught the verified F21 2025-09-03 00:00 frozen split-by-NaN case!
    assert "is_frozen" in panel_tr.columns
    assert panel_tr["is_frozen"].sum() >= 4500
    assert panel_te["is_frozen"].sum() >= 1000

    f21_row = panel_tr[
        (panel_tr["feeder_id"] == "F21")
        & (panel_tr["ts_pkt"] == pd.Timestamp("2025-09-03 00:00:00"))
    ]
    assert len(f21_row) == 1
    assert f21_row["is_frozen"].iloc[0] == 1
    assert pd.isna(f21_row["clean_load_mw"].iloc[0])
    assert f21_row["is_pure_clean"].iloc[0] == 0

    # Check unlogged :30 partial shedding case F01 2025-07-10 20:00 is caught!
    f01_row = panel_tr[
        (panel_tr["feeder_id"] == "F01")
        & (panel_tr["ts_pkt"] == pd.Timestamp("2025-07-10 20:00:00"))
    ]
    assert len(f01_row) == 1
    assert f01_row["is_pure_clean"].iloc[0] == 0
