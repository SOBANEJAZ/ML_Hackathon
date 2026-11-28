from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


# 5 contiguous temporal folds covering 2025-03-08 .. 2026-06-30.
# Fold 1 covers peak summer/monsoon 2025 (Jul-Sep, matching test windows 0-9).
# Fold 2 covers autumn 2025 (Sep-Dec, matching test windows 10-14).
# Fold 3 & 4 cover post-F40 / post-F12-split 2026 regime.
FOLD_BOUNDS: List[Tuple[str, str]] = [
    ("2025-03-08", "2025-06-15"),
    ("2025-06-16", "2025-09-20"),
    ("2025-09-21", "2025-12-25"),
    ("2025-12-26", "2026-03-31"),
    ("2026-04-01", "2026-06-30"),
]


def assign_temporal_folds(dates: pd.Series) -> np.ndarray:
    """Assign each row's date to fold 0..4 (-1 if before 2025-03-08 warm-up)."""
    dt = pd.to_datetime(dates).dt.normalize()
    folds = np.full(len(dt), -1, dtype=np.int8)
    for k, (lo, hi) in enumerate(FOLD_BOUNDS):
        mask = (dt >= pd.Timestamp(lo)) & (dt <= pd.Timestamp(hi))
        folds[mask.to_numpy()] = k
    return folds


def get_purged_fold_masks(
    dates: pd.Series,
    folds: np.ndarray,
    val_fold: int,
    purge_days: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (train_mask, val_mask) with +/- purge_days buffer around val_fold boundaries."""
    dt = pd.to_datetime(dates).dt.normalize()
    lo, hi = FOLD_BOUNDS[val_fold]
    lo_ts = pd.Timestamp(lo)
    hi_ts = pd.Timestamp(hi)

    val_mask = (folds == val_fold)
    purge_lo = lo_ts - pd.Timedelta(days=purge_days)
    purge_hi = hi_ts + pd.Timedelta(days=purge_days)
    in_purge = (dt >= purge_lo) & (dt <= purge_hi)

    train_mask = (folds >= 0) & (~val_mask) & (~in_purge.to_numpy())
    return train_mask, val_mask


def get_slice_masks(dates: pd.Series) -> dict[str, np.ndarray]:
    """Key diagnostic slices matching test seasonality & post-split regime."""
    dt = pd.to_datetime(dates).dt.normalize()
    return {
        "all": np.ones(len(dt), dtype=bool),
        "jul_oct_2025": ((dt >= "2025-07-01") & (dt <= "2025-10-31")).to_numpy(),
        "post_split_2026": (dt >= "2026-02-08").to_numpy(),
    }
