"""Tạo số liệu tổng hợp dashboard từ train/validation, không đọc test."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "processed" / "splits"
REPORTS = ROOT / "reports"
OUTPUT = ROOT / "src" / "web" / "dashboard_data.json"


def _market_summary() -> tuple[list[dict], dict, str]:
    parts = [
        pd.read_parquet(SPLITS / f"{name}.parquet", columns=["published_at", "price", "area", "province_name"])
        for name in ("train", "validation")
    ]
    data = pd.concat(parts, ignore_index=True)
    data["price"] = pd.to_numeric(data["price"], errors="coerce")
    data["area"] = pd.to_numeric(data["area"], errors="coerce")
    data = data.loc[
        data["price"].gt(0)
        & np.isfinite(data["price"])
        & data["province_name"].notna()
    ].copy()
    data["price_per_m2"] = data["price"] / data["area"].where(data["area"].gt(0))

    grouped = data.groupby("province_name", sort=False).agg(
        listing_count=("price", "size"),
        median_listing_price_vnd=("price", "median"),
        median_price_per_m2_vnd=("price_per_m2", "median"),
    ).reset_index().rename(columns={"province_name": "name"})
    grouped = grouped.sort_values("median_price_per_m2_vnd", ascending=False)
    grouped = grouped.astype(object).where(pd.notna(grouped), None)
    rows = grouped.to_dict(orient="records")
    highest = max(rows, key=lambda row: row["median_listing_price_vnd"])
    start = min(part["published_at"].min() for part in parts)[:10]
    end = max(part["published_at"].max() for part in parts)[:10]
    return rows, {
        "total_listings": int(data.shape[0]),
        "province_count": int(grouped.shape[0]),
        "highest_median": highest,
    }, f"{start} – {end}"


def _evaluation_summary() -> dict:
    valid = pd.read_parquet(
        SPLITS / "validation.parquet",
        columns=["published_at", "price", "province_name"],
    )
    predictions = pd.read_csv(REPORTS / "validation_ridge_lasso_residuals.csv")
    lasso = predictions.loc[predictions["model"].eq("Lasso")].copy().reset_index(drop=True)
    valid = valid.reset_index(drop=True)

    if len(valid) != len(lasso):
        raise ValueError("Số dòng validation không khớp với dự đoán Lasso đã lưu.")
    if not np.array_equal(valid["published_at"].astype(str), lasso["published_at"].astype(str)):
        raise ValueError("Thứ tự dòng validation không khớp; từ chối ghép sai địa phương.")
    if not np.array_equal(valid["price"].to_numpy(), lasso["actual_price"].to_numpy()):
        raise ValueError("Giá thực tế validation không khớp với file dự đoán đã lưu.")

    lasso["province_name"] = valid["province_name"].to_numpy()
    labels = pd.qcut(lasso["actual_log_price"], q=10, labels=False, duplicates="drop")
    lasso["actual_price_group"] = labels
    deciles = lasso.groupby("actual_price_group", observed=True).agg(
        rows=("actual_price", "size"),
        actual_median_vnd=("actual_price", "median"),
        predicted_median_vnd=("predicted_price", "median"),
    ).reset_index(drop=True).to_dict(orient="records")
    regions = lasso.groupby("province_name").agg(
        rows=("actual_price", "size"),
        mae_log=("residual_log", lambda values: np.abs(values).mean()),
        mae_vnd=("residual_vnd", lambda values: np.abs(values).mean()),
    ).reset_index().rename(columns={"province_name": "name"}).sort_values("mae_log", ascending=False)

    metric_table = pd.read_csv(REPORTS / "model_comparison.csv")
    metrics = []
    for row in metric_table.to_dict(orient="records"):
        metrics.append({
            "name": row["model_name"],
            "val_rmse_log": row["val_rmse_log"],
            "val_mae_log": row["val_mae_log"],
            "val_r2_log": row["val_r2_log"],
            "val_mape_pct": row["val_mape_pct"],
            "cv_rmse_log_mean": row["cv_rmse_log_mean"],
            "cv_rmse_log_std": row["cv_rmse_log_std"],
            "cv_mae_log_mean": row["cv_mae_log_mean"],
            "cv_mae_log_std": row["cv_mae_log_std"],
            "weighted_score": row["weighted_score"],
        })
    return {
        "rows": int(len(lasso)),
        "period": f"{valid['published_at'].min()[:10]} – {valid['published_at'].max()[:10]}",
        "actual_predicted_deciles": deciles,
        "mae_by_province": regions.to_dict(orient="records"),
        "model_metrics": metrics,
    }


def main() -> None:
    market_rows, market_totals, market_period = _market_summary()
    data = {
        "source": "tinixai/vietnam-real-estates",
        "market": {
            **market_totals,
            "period": market_period,
            "scope": "Train + validation; chỉ nhà riêng có giá dương và địa phương hợp lệ; không gồm test.",
            "by_province": market_rows,
        },
        "evaluation": _evaluation_summary(),
        "test_used": False,
    }
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote aggregate dashboard data to {OUTPUT.relative_to(ROOT)}; test not read.")


if __name__ == "__main__":
    main()
