"""Dataset loading, split and training recipe for the four released tasks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import duet_shell as base

# --- ETTh2 (hourly ETT, official 12/4/4-month split) ------------------------

def load_ett_hourly(path: Path):
    data = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    if data.columns.tolist() != base.ETT_CHANNELS or len(data) < 14400:
        raise ValueError("Expected the full ETTh2 CSV (date + seven ETT channels, wide format)")
    series = data.iloc[:14400].copy()
    if (not np.isfinite(series.values).all()
            or not np.all(np.diff(series.index.values) == np.timedelta64(1, "h"))):
        raise ValueError("ETTh2's first 14,400 rows must be finite hourly observations")
    split = {"rows": 14400, "tv_end": 11520, "train_end": 8640, "train_ratio_in_tv": 0.75}
    return series, split


# --- ETTm1 (15-minute ETT, official 12/4/4-month split) ---------------------

def load_ett_minute(path: Path):
    meta_rows, channels = 57600, base.ETT_CHANNELS
    raw = pd.read_csv(path)
    if list(raw.columns) == ["date", "data", "cols"]:
        order = list(dict.fromkeys(raw["cols"].tolist()))
        if order != channels:
            raise ValueError(f"Unexpected ETTm channel order: {order}")
        counts = raw.groupby("cols", sort=False).size().to_dict()
        if any(count < meta_rows for count in counts.values()):
            raise ValueError(f"ETTm CSV shorter than the official boundary: {counts}")
        values = {c: raw.loc[raw["cols"] == c, "data"].to_numpy(dtype=np.float64)[:meta_rows]
                  for c in channels}
        series = pd.DataFrame(values)
        dates = raw.loc[raw["cols"] == channels[0], "date"].iloc[:meta_rows]
        series.index = pd.to_datetime(dates.to_numpy())
    else:
        if raw.columns.tolist() != ["date", *channels]:
            raise ValueError(f"Unexpected ETTm CSV columns: {raw.columns.tolist()}")
        series = raw.set_index("date").iloc[:meta_rows].copy()
        series.index = pd.to_datetime(series.index)
    series.index.name = "date"
    if len(series) != meta_rows or not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError("ETTm1 data is not finite at the official boundary")
    if not np.all(np.diff(series.index.values) == np.timedelta64(15, "m")):
        raise ValueError("ETTm1 timestamps are not contiguous 15-minute samples")
    split = {"rows": meta_rows, "tv_end": 46080, "train_end": 34560, "train_ratio_in_tv": 0.75}
    return series, split


# --- Weather / CzeLan (OpenTS long format, 7:1:2 split) ---------------------
#   rows, channels, train_end, train ratio inside train+val, sampling minutes
LONG_META = {
    "Weather": (52696, 21, 36886, 0.875, 10),
    "CzeLan": (19934, 11, 13953, 0.875, 30),
}


def load_long(path: Path, dataset):
    rows, channel_count, train_end_expected, ratio, step_minutes = LONG_META[dataset]
    raw = pd.read_csv(path)
    if raw.columns.tolist() == ["date", "data", "cols"]:
        channels = list(dict.fromkeys(raw["cols"].tolist()))
        if len(channels) != channel_count:
            raise ValueError(f"Expected {channel_count} channels, got {len(channels)}")
        counts = raw.groupby("cols", sort=False).size().to_dict()
        if any(v < rows for v in counts.values()):
            raise ValueError(f"CSV shorter than metadata boundary: {counts}")
        values = {c: raw.loc[raw["cols"] == c, "data"].to_numpy(dtype=np.float64)[:rows]
                  for c in channels}
        series = pd.DataFrame(values)
        dates = raw.loc[raw["cols"] == channels[0], "date"].to_numpy()[:rows]
    else:
        if len(raw.columns) != channel_count + 1:
            raise ValueError(f"Unexpected wide CSV columns: {raw.columns.tolist()[:5]}")
        series = raw.iloc[:rows, 1:].copy()
        dates = raw.iloc[:rows, 0].to_numpy()
    try:
        parsed = pd.to_datetime(dates)
        if parsed.isna().any():
            raise ValueError
        index = parsed
    except (ValueError, TypeError):
        index = pd.date_range("2000-01-01", periods=rows, freq=pd.Timedelta(minutes=step_minutes))
    series.index = pd.Index(index, name="date")
    series = series.astype(np.float64)
    if len(series) != rows or not np.isfinite(series.to_numpy()).all():
        raise ValueError(f"{dataset} data is not finite at the official boundary")
    tv_end = int(0.8 * rows)
    train_end = int(tv_end * ratio)
    if train_end != train_end_expected:
        raise ValueError(f"Split mismatch for {dataset}: {train_end} != {train_end_expected}")
    split = {"rows": rows, "tv_end": tv_end, "train_end": train_end, "train_ratio_in_tv": ratio}
    return series, split
