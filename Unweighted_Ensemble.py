# Copyright 2026 DouhanWang. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
import argparse
from pathlib import Path
from Ensemble import (
    NEW_DATES,
    TARGET_LENGTHS,
    align_to_expected_dates,
    combine_forecasts,
    get_ref_true,
    load_clean_df,
    load_mean_wis_from_npy,
)
from recompute_wis import compute_and_save


def unweighted_ensemble(dfs, expected_dates):
    weights = [1.0 / len(dfs)] * len(dfs)
    return combine_forecasts(dfs, weights, expected_dates), weights


# -----------------------------
# 5. 主程序与成员配置
# -----------------------------
fixed_members = [
    ("ARIMA", "real"),
    ("TabPFN_ts", "real"),
]

selectable_members = [
    ("DLinear", ["real", "augmented", "combined"]),
    ("LSTM", ["real", "augmented", "combined"]),
    ("Autoformer", ["real", "augmented", "combined"]),
]

def run_one_country(results_root: Path, country: str, target: str):
    # 输出文件夹名字依然叫 ensemble_real，方便后续评测流程的无缝对接
    out_dir = results_root / f"Ensembleun_real_{country}_{target}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for step in [1, 2, 3, 4]:
        target_len = TARGET_LENGTHS[step]
        expected_dates = NEW_DATES[-target_len:]

        ref_true_df = get_ref_true(results_root, country, target, expected_dates)

        chosen_dfs = []
        chosen_meanwis = []
        chosen_tags = []

        # --- 固定的成员 ---
        for model, data in fixed_members:
            folder = f"{model}_{data}_{country}_{target}"
            run_dir = results_root / folder

            mean_wis = load_mean_wis_from_npy(run_dir, step, expected_dates)
            fcsv = run_dir / f"rolling_pred_step{step}.csv"
            
            df = load_clean_df(fcsv)
            df = align_to_expected_dates(df, expected_dates, fcsv)

            if ref_true_df is not None:
                df["true"] = ref_true_df["true"].to_numpy()

            chosen_dfs.append(df)
            chosen_meanwis.append(mean_wis)
            chosen_tags.append(folder)

        # --- 可选的成员 (依然选取表现最好的变体加入等权融合) ---
        for model, data_list in selectable_members:
            best = None
            for data in data_list:
                folder = f"{model}_{data}_{country}_{target}"
                run_dir = results_root / folder
                npy_path = run_dir / f"wis_point_step{step}.npy"
                if not npy_path.exists(): continue
                
                try:
                    mw = load_mean_wis_from_npy(run_dir, step, expected_dates)
                except (OSError, ValueError) as exc:
                    print(f"[SKIP] {folder} step {step}: {exc}")
                    continue
                if best is None or mw < best[0]:
                    best = (mw, folder, run_dir)

            if best is None:
                raise FileNotFoundError(f"No WIS files found for {model} {country} {target} step{step}")
            mean_wis, folder, run_dir = best
            fcsv = run_dir / f"rolling_pred_step{step}.csv"
            
            df = load_clean_df(fcsv)
            df = align_to_expected_dates(df, expected_dates, fcsv)

            if ref_true_df is not None:
                df["true"] = ref_true_df["true"].to_numpy()

            chosen_dfs.append(df)
            chosen_meanwis.append(mean_wis)
            chosen_tags.append(folder)

        # 【核心修改】：调用无权重的集成方法
        ens_df, weights = unweighted_ensemble(chosen_dfs, expected_dates)
        out_path = out_dir / f"rolling_pred_step{step}.csv"
        ens_df.to_csv(out_path, index=False)
        compute_and_save(out_path)

        print(f"\n=== Unweighted Ensemble {country} {target} step{step} ===")
        print(f"  --> 强制对齐长度: {target_len} 个点")
        for tag, mw in zip(chosen_tags, chosen_meanwis):
            print(f"  成员: {tag:35s} | (仅供参考) mean WIS={mw:.6f}")
        print("  绝对等分权重:", [float(f"{x:.4f}") for x in weights])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=str, default="results")
    ap.add_argument("--target", type=str, default="ILI")
    ap.add_argument("--country", type=str, default=None)
    ap.add_argument("--countries", type=str, default=None)
    ap.add_argument("--all9", action="store_true")
    args = ap.parse_args()

    results_root = Path(args.results_root)
    target = args.target
    preset9 = ["Belgium", "Czechia", "Denmark", "France", "Ireland", "Italy", "Netherlands", "Poland", "Romania"]

    countries = preset9
    if args.countries: countries = [c.strip() for c in args.countries.split(",") if c.strip()]
    elif args.country: countries = [args.country]

    for c in countries:
        print(f"\n\n######## 开始计算 Unweighted Ensemble: {c} ########")
        try:
            run_one_country(results_root, c, target)
        except Exception as e:
            print(f"[ERROR] {c}: {e}")

if __name__ == "__main__":
    main()