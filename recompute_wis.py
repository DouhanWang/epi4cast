# Copyright 2026 DouhanWang. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from utils.metrics import forecast_quantiles, weighted_interval_score


def normalize_date_key(date_series):
    """Normalize mixed date formats to YYYY-MM-DD keys for merging."""
    s = date_series.astype(str).str.strip()
    parsed = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")

    missing = parsed.isna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(
            s.loc[missing], format="%d/%m/%Y", errors="coerce"
        )

    missing = parsed.isna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(
            s.loc[missing], dayfirst=True, errors="coerce"
        )

    return parsed.dt.strftime("%Y-%m-%d")


def load_prediction_frame(prediction_path):
    frame = pd.read_csv(prediction_path)
    true_col = next((c for c in frame if c.lower() == "true"), None)
    run = re.fullmatch(r"TabPFN_ts_(.+)", prediction_path.parent.name, flags=re.IGNORECASE)
    if run and "train_end" in frame and true_col is None:
        # Historical TabPFN exports had their dates replaced with the step-1 dates.
        dataset_name = run[1]
        dataset_path = Path(__file__).resolve().parent / "dataset" / f"{dataset_name}.csv"
        observed = pd.read_csv(dataset_path)
        if "item_id" in frame and "item_id" in observed:
            item_id = frame["item_id"].unique()
            if len(item_id) != 1:
                raise ValueError("Expected one item per historical TabPFN run.")
            observed = observed.loc[observed["item_id"] == item_id[0]]
        step = int(re.search(r"step(\d+)\.csv$", prediction_path.name).group(1))
        truth_index = frame["train_end"].astype(int) + step - 1
        valid = truth_index.between(0, len(observed) - 1)
        truth = observed.iloc[truth_index[valid]]
        dates = pd.to_datetime(
            truth["anno"].astype(str) + "-W" + truth["settimana"].astype(str).str.zfill(2) + "-1",
            format="%G-W%V-%u",
        )
        frame = frame.loc[valid].copy()
        frame["date"] = dates.to_numpy()
        frame["true"] = truth["incidenza"].to_numpy()
    return frame


def compute_and_save(prediction_path, truth_path=None):
    """Recompute WIS from saved forecasts and date-matched observations."""
    prediction_path = Path(prediction_path)
    step = int(re.search(r"step(\d+)\.csv$", prediction_path.name).group(1))
    frame = load_prediction_frame(prediction_path)
    quantiles = forecast_quantiles(frame)
    date_col = next(name for name in ("date", "timestamp") if name in frame)
    dates = normalize_date_key(frame[date_col])
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Forecast dates must be valid and unique.")

    true_col = next((col for col in frame if col.lower() == "true"), None)
    if true_col is not None and frame[true_col].notna().any():
        true = pd.to_numeric(frame[true_col], errors="coerce").to_numpy()
    else:
        if truth_path is None:
            raise ValueError("A date-matched observation CSV is required.")
        truth = pd.read_csv(truth_path)
        true_col = next(col for col in truth if col.lower() == "true")
        truth_dates = normalize_date_key(truth["date"])
        if truth_dates.isna().any() or truth_dates.duplicated().any():
            raise ValueError("Observation dates must be valid and unique.")
        observed = pd.Series(pd.to_numeric(truth[true_col], errors="coerce").to_numpy(),
                             index=truth_dates)
        true = dates.map(observed).to_numpy()

    wis = weighted_interval_score(quantiles, true)
    valid = np.isfinite(wis)
    if not valid.any():
        raise ValueError("No date-matched rows with a complete quantile grid and observation.")
    out_path = prediction_path.with_name(f"wis_point_step{step}.npy")
    np.save(out_path, wis[valid])
    np.save(out_path.with_name(f"wis_dates_step{step}.npy"), dates[valid].to_numpy(dtype=str))
    return out_path, wis[valid]


def main():
    parser = argparse.ArgumentParser(description="Recompute WIS from saved quantile forecasts.")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--run-pattern", default="*")
    args = parser.parse_args()

    saved = 0
    skipped = 0
    for run in sorted(args.results_root.glob(args.run_pattern)):
        for path in sorted(run.glob("rolling_pred_step*.csv")):
            match = re.search(r"_(real|simulated|augmented|combined)_([^_]+)_([^_]+)", run.name)
            truth_path = None
            if match:
                kind, country, target = match.groups()
                kind = "simulated" if kind == "simulated" else "real"
                truth_path = args.results_root / f"Naive_{kind}_{country}_{target}" / path.name
            try:
                out_path, wis = compute_and_save(path, truth_path)
                print(f"[OK] {out_path} | mean WIS={wis.mean():.4f} | n={len(wis)}")
                saved += 1
            except (ValueError, OSError, KeyError, StopIteration) as exc:
                print(f"[SKIP] {path}: {exc}")
                skipped += 1
    print(f"Saved {saved} WIS files, skipped {skipped} forecast files.")


if __name__ == "__main__":
    main()
