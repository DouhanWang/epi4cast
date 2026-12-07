# Copyright 2026 DouhanWang. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
from __future__ import annotations
from pathlib import Path
import pandas as pd

from utils.metrics import WIS_COLUMNS, WIS_QUANTILES

COUNTRY_FULL = {
    "BE": "Belgium",
    "CZ": "Czechia",
    "DK": "Denmark",
    "FR": "France",
    "IE": "Ireland",
    "IT": "Italy",
    "NL": "Netherlands",
    "PL": "Poland",
    "RO": "Romania",
}

def build_respicast_wide_targetcol(
    respicast_dir: str | Path | None = None,
    out_root: str | Path | None = None,
    countries: list[str] | None = None,
    target_name: str = "ILI incidence",
    steps=(1, 2, 3, 4),
    clip_lower_at_zero: bool = True,
    model_label: str = "Respicast",
    target_dates_by_step: dict[int, pd.DatetimeIndex] | None = None,
) -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir  

    if countries is None:
        countries = ["BE", "CZ", "DK", "FR", "IE", "IT", "NL", "PL", "RO"]

    if respicast_dir is None:
        respicast_dir = project_root / "dataset" / "Respicast"
    else:
        respicast_dir = Path(respicast_dir)

    if out_root is None:
        out_root = project_root / "results"
    else:
        out_root = Path(out_root)

    csv_files = sorted({*respicast_dir.rglob("*.csv"), *respicast_dir.rglob("*.CSV")})
    if not csv_files:
        raise FileNotFoundError(f"No CSV files under: {respicast_dir.resolve()}")

    keep_cols = [
        "origin_date", "target", "target_end_date",
        "horizon", "location", "output_type", "output_type_id", "value"
    ]

    frames = []
    for fp in csv_files:
        df = pd.read_csv(fp)
        miss = [c for c in keep_cols if c not in df.columns]
        if miss:
            print(f"[WARN] Skip {fp.name}: missing {miss}")
            continue
        frames.append(df[keep_cols].copy())

    if not frames:
        raise RuntimeError("No valid Respicast CSVs (missing required columns).")

    all_df = pd.concat(frames, ignore_index=True)

   
    all_df = all_df[all_df["target"] == target_name].copy()
    all_df["target_end_date"] = pd.to_datetime(all_df["target_end_date"], errors="coerce")
    all_df["horizon"] = pd.to_numeric(all_df["horizon"], errors="coerce").astype("Int64")
    all_df["value"] = pd.to_numeric(all_df["value"], errors="coerce")
    all_df["output_type"] = all_df["output_type"].astype(str).str.lower()
    all_df["output_type_id"] = pd.to_numeric(all_df["output_type_id"], errors="coerce")
    all_df = all_df.dropna(subset=["target_end_date", "horizon", "location", "output_type", "value"])

    for country in countries:
        full = COUNTRY_FULL.get(country, country)
        out_dir = out_root / f"{model_label}_real_{full}_ILI"
        out_dir.mkdir(parents=True, exist_ok=True)

        df_c = all_df[all_df["location"] == country].copy()
        if df_c.empty:
            print(f"[INFO] No rows for country={country}")
            continue

        for step in steps:
            df_h = df_c[df_c["horizon"] == step].copy()
            # The hub labels weeks by Sunday; this project labels them by Monday.
            df_h["date"] = df_h["target_end_date"] - pd.Timedelta(days=6)
            if target_dates_by_step is not None:
                df_h = df_h[df_h["date"].isin(target_dates_by_step[step])]
            if df_h.empty:
                print(f"[INFO] No rows for {country} horizon={step}")
                continue

            quantiles = df_h[
                df_h["output_type"].eq("quantile") & df_h["output_type_id"].isin(WIS_QUANTILES)
            ]
            wide = quantiles.pivot_table(
                index=["date", "origin_date"], columns="output_type_id",
                values="value", aggfunc="last",
            ).reindex(columns=WIS_QUANTILES)
            median = df_h[df_h["output_type"].eq("median")].groupby(
                ["date", "origin_date"]
            )["value"].last()
            wide[0.5] = wide[0.5].fillna(median)
            wide.columns = list(WIS_COLUMNS)
            wide = wide.reset_index().sort_values(["date", "origin_date"])
            wide = wide.drop_duplicates("date", keep="last")
            if clip_lower_at_zero:
                wide[list(WIS_COLUMNS)] = wide[list(WIS_COLUMNS)].clip(lower=0.0)
            wide["target"] = wide["q0.5"]
            wide["pred"] = wide["target"]
            wide["lower80"] = wide["q0.1"]
            wide["upper80"] = wide["q0.9"]
            wide["date"] = wide["date"].dt.strftime("%Y-%m-%d")

            out_path = out_dir / f"rolling_pred_step{step}.csv"
            wide.to_csv(out_path, index=False)
            print(f"[OK] Saved {out_path} (rows={len(wide)})")


if __name__ == "__main__":
    build_respicast_wide_targetcol()
