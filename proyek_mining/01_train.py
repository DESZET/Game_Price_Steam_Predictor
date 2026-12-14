"""Train and evaluate the project's price and discount models."""

import argparse
import json
import os
import shutil
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model_pipeline import (
    MODEL_VERSION, PRICE_FEATURES, DISCOUNT_FEATURES, build_features,
    train_models, predict_game,
)

PRICE_COL = "price_idr"
MAX_PRICE = 5_000_000
MODEL_PRICE = "model_price_steam.joblib"
MODEL_DISC = "model_discount_steam.joblib"
CLEAN_CSV = "ml_ready_steam_clean.csv"
METRICS_JSON = "evaluation_metrics.json"


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.rename(columns={"price_usd": "price_idr", "regular_usd": "regular_idr"}, inplace=True)
    if "shop" in df:
        df = df[df["shop"].astype(str).str.casefold() == "steam"].copy()
    df[PRICE_COL] = pd.to_numeric(df[PRICE_COL], errors="coerce")
    df["app_id"] = pd.to_numeric(df["app_id"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=[PRICE_COL, "app_id", "date"])
    df = df[(df[PRICE_COL] > 0) & (df[PRICE_COL] <= MAX_PRICE)].copy()
    df["app_id"] = df["app_id"].astype(int)
    if df.empty:
        raise ValueError("Dataset kosong setelah filter Steam dan harga valid.")
    return df


def save_report_plot(price_bundle, discount_bundle, metrics: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    price_metrics = metrics["price_model"]
    base_names = ["Linear Regression", "Decision Tree", "Random Forest"]
    base_keys = ["baseline_linear_regression", "baseline_decision_tree", None]
    mae_values = [price_metrics[k]["mae"] if k else price_metrics["mae"] for k in base_keys]
    axes[0].bar(base_names, mae_values, color=["#9aa0a6", "#5c8dbc", "#2e8b57"])
    axes[0].set_title("MAE harga pada data uji (IDR)")
    axes[0].tick_params(axis="x", rotation=18)

    importance = price_bundle["model"].feature_importances_
    order = np.argsort(importance)[-10:]
    axes[1].barh(np.array(PRICE_FEATURES)[order], importance[order], color="#388bfd")
    axes[1].set_title("10 feature importance teratas")

    auc_values = [discount_bundle["metrics"].get("baseline_decision_tree_auc", np.nan),
                  discount_bundle["metrics"].get("auc", np.nan)]
    axes[2].bar(["Decision Tree", "HistGradientBoosting"], auc_values,
                color=["#9aa0a6", "#2e8b57"])
    axes[2].set_ylim(0, 1)
    axes[2].set_title("AUC klasifikasi diskon")
    axes[2].tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig("training_report.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Steam price and discount models")
    parser.add_argument("--input", default="dataset_steam/ml_ready_dataset.csv")
    parser.add_argument("--game", default=None, help="Game contoh untuk prediksi 12 bulan")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {args.input}")

    raw = load_and_clean(args.input)
    data = build_features(raw)
    data.to_csv(CLEAN_CSV, index=False)
    price_bundle, discount_bundle, split = train_models(data, train_ratio=0.8)

    game_count = int(data["app_id"].nunique())
    dataset_info = {
        "rows": int(len(data)), "games": game_count,
        "date_start": data["date"].min().strftime("%Y-%m-%d"),
        "date_end": data["date"].max().strftime("%Y-%m-%d"),
        "price_mean_idr": float(data[PRICE_COL].mean()),
        "price_median_idr": float(data[PRICE_COL].median()),
        "price_min_idr": float(data[PRICE_COL].min()),
        "price_max_idr": float(data[PRICE_COL].max()),
        "discount_rate": float(data["has_discount"].mean()),
        "rows_with_discount": int(data["has_discount"].sum()),
        "rows_without_discount": int((data["has_discount"] == 0).sum()),
        "columns": int(len(data.columns)),
    }
    importance = sorted(
        [{"feature": name, "importance_pct": float(value * 100)}
         for name, value in zip(PRICE_FEATURES, price_bundle["model"].feature_importances_)],
        key=lambda item: item["importance_pct"], reverse=True,
    )
    metrics = {
        "model_version": MODEL_VERSION,
        "dataset": dataset_info,
        "split": split,
        "price_model": price_bundle["metrics"],
        "discount_model": discount_bundle["metrics"],
        "feature_importance_price": importance,
        "features": {"price": PRICE_FEATURES, "discount": DISCOUNT_FEATURES},
        "feature_definitions": {
            "rolling_30": "30 prior records per game, not 30 calendar days",
            "lag_7": "7 prior records per game",
            "historical_discount_statistics": "expanding statistics over rows before the prediction row",
            "price_tier_idr_bins": [50000, 150000, 300000, 500000],
            "days_since_last_discount": "calendar days since the previous discount record",
        },
        "parameters": {
            "random_forest": {"n_estimators": 300, "max_depth": 15, "min_samples_leaf": 3, "random_state": 42},
            "hist_gradient_boosting": {"max_iter": 300, "max_depth": 5, "learning_rate": 0.05, "random_state": 42},
        },
    }
    joblib.dump(price_bundle, MODEL_PRICE)
    joblib.dump(discount_bundle, MODEL_DISC)
    with open(METRICS_JSON, "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, ensure_ascii=False, indent=2, allow_nan=True)

    deploy_dir = "GAME_PREDICTION"
    if os.path.isdir(deploy_dir):
        for artifact in (MODEL_PRICE, MODEL_DISC, CLEAN_CSV, "model_pipeline.py"):
            shutil.copy2(artifact, os.path.join(deploy_dir, artifact))

    print(f"Dataset: {dataset_info}")
    print(f"Time split: {split}")
    print(f"Price RF metrics: {price_bundle['metrics']}")
    print(f"Discount HGB metrics: {discount_bundle['metrics']}")
    print(f"Metrik lengkap: {METRICS_JSON}")
    print("Catatan: rolling_30 berarti 30 catatan sebelumnya, bukan 30 hari.")

    if not args.no_plot:
        save_report_plot(price_bundle, discount_bundle, metrics)
    game = args.game
    if game:
        found = data[data["game_name"].astype(str).str.contains(game, case=False, na=False)]
        if found.empty:
            print(f"Game '{game}' tidak ada pada dataset; lewati prediksi contoh.")
        else:
            result = predict_game(price_bundle, discount_bundle,
                                  data[data["app_id"] == int(found.iloc[0]["app_id"])])
            print(f"Prediksi contoh {result['game_name']}: {result['verdict_label']} | "
                  f"bulan {result['months'][result['best_idx']]} | "
                  f"harga Rp{result['best_price']:,.0f}")

    token = os.getenv("MLFLOW_TRACKING_PASSWORD")
    if token:
        try:
            import mlflow
            username = os.getenv("MLFLOW_TRACKING_USERNAME", "")
            uri = os.getenv("MLFLOW_TRACKING_URI")
            if uri:
                mlflow.set_tracking_uri(uri)
            if username:
                os.environ["MLFLOW_TRACKING_USERNAME"] = username
            os.environ["MLFLOW_TRACKING_PASSWORD"] = token
            mlflow.set_experiment("steam-price-predictor")
            with mlflow.start_run(run_name=f"{MODEL_VERSION}_{datetime.now():%Y%m%d_%H%M%S}"):
                mlflow.log_params(metrics["parameters"]["random_forest"])
                mlflow.log_metrics({
                    "price_mae": price_bundle["metrics"]["mae"],
                    "price_rmse": price_bundle["metrics"]["rmse"],
                    "price_r2": price_bundle["metrics"]["r2"],
                    "discount_auc": discount_bundle["metrics"]["auc"],
                })
                for artifact in (MODEL_PRICE, MODEL_DISC, CLEAN_CSV, METRICS_JSON):
                    mlflow.log_artifact(artifact)
        except Exception as exc:
            print(f"MLflow dilewati: {exc}")
    else:
        print("MLflow dilewati (opsional); tidak ada kredensial hard-coded.")


if __name__ == "__main__":
    main()
