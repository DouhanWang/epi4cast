# Copyright 2026 DouhanWang. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
import argparse
from pathlib import Path

import pandas as pd

from Ensemble import NEW_DATES, TARGET_LENGTHS
from extract_respicast_point_pred import COUNTRY_FULL, build_respicast_wide_targetcol
from recompute_wis import compute_and_save
from utils.metrics import WIS_COLUMNS


def main():
    parser = argparse.ArgumentParser(description="Score ILI forecasts from the RespiCast archive.")
    parser.add_argument("--qmul-seir", action="store_true", help="Import the individual QMUL-SEIR forecasts.")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    root = project / "results"
    expected_dates = pd.to_datetime(NEW_DATES, format="%d/%m/%Y")
    by_step = {step: expected_dates[-length:] for step, length in TARGET_LENGTHS.items()}
    label = "SEIR" if args.qmul_seir else "Respicast"
    build_respicast_wide_targetcol(
        respicast_dir=project / "dataset" / "QMUL-SEIR" if args.qmul_seir else None,
        out_root=root,
        clip_lower_at_zero=not args.qmul_seir,
        model_label=label,
        target_dates_by_step=by_step if args.qmul_seir else None,
    )
    coverage = []
    for country in COUNTRY_FULL.values():
        forecasts = root / f"{label}_real_{country}_ILI"
        truth = root / f"Naive_real_{country}_ILI"
        for step in range(1, 5):
            name = f"rolling_pred_step{step}.csv"
            prediction_path = forecasts / name
            n_scored = 0
            try:
                path, wis = compute_and_save(prediction_path, truth / name)
                n_scored = len(wis)
                print(f"[OK] {path} | mean WIS={wis.mean():.4f} | n={len(wis)}")
            except (OSError, ValueError) as exc:
                print(f"[SKIP] {country} step {step}: {exc}")
            if args.qmul_seir:
                available_dates = pd.DatetimeIndex([])
                if prediction_path.exists():
                    complete = pd.read_csv(prediction_path).dropna(subset=list(WIS_COLUMNS))
                    available_dates = pd.DatetimeIndex(pd.to_datetime(complete["date"]))
                missing = by_step[step].difference(available_dates)
                coverage.append({
                    "country": country,
                    "step": step,
                    "expected_weeks": len(by_step[step]),
                    "weeks_with_quantiles": len(by_step[step]) - len(missing),
                    "wis_scored_weeks": n_scored,
                    "missing_target_weeks": ", ".join(missing.strftime("%Y-%m-%d")),
                })
    if args.qmul_seir:
        coverage_path = root / "qmul_seir_coverage.csv"
        pd.DataFrame(coverage).to_csv(coverage_path, index=False)
        print(f"[OK] Saved {coverage_path}")


if __name__ == "__main__":
    main()
