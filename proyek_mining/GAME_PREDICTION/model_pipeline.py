"""Shared, leakage-aware feature, training and inference pipeline.

The model predicts the observed Steam price (regression) and discount occurrence
(classification) as separate tasks. Rolling windows are measured in prior records,
not calendar days.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

MODEL_VERSION = "steam-price-discount-v1"
PRICE_FEATURES = [
    "price_normal", "month", "year", "dayofweek", "rolling_mean_30",
    "rolling_min_30", "rolling_max_30", "lag_price_7", "price_tier",
    "hist_max_discount", "hist_median_discount", "discount_frequency",
    "days_since_last_discount", "game_age_years", "log_recommendations",
]
DISCOUNT_FEATURES = [
    "month", "year", "dayofweek", "rolling_mean_30", "rolling_min_30",
    "lag_discount_7", "price_tier", "hist_max_discount",
    "hist_median_discount", "discount_frequency", "days_since_last_discount",
    "game_age_years", "log_recommendations",
]


WIB = timezone(timedelta(hours=7))
MONTH_NAMES = (
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
)


def price_tier(price: float) -> int:
    return int(np.digitize(float(price), [50_000, 150_000, 300_000, 500_000]))


def build_features(source: pd.DataFrame) -> pd.DataFrame:
    """Rebuild all model features from raw columns using only prior records."""
    df = source.copy()
    if "game_age_years" in df:
        df["__source_game_age"] = pd.to_numeric(df["game_age_years"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["price_idr"] = pd.to_numeric(df["price_idr"], errors="coerce")
    df["discount_pct"] = pd.to_numeric(df["discount_pct"], errors="coerce").fillna(0.0)
    df["app_id"] = pd.to_numeric(df["app_id"], errors="coerce")
    df = df.dropna(subset=["date", "price_idr", "app_id"])
    df["app_id"] = df["app_id"].astype(int)
    df = df.sort_values(["date", "app_id"], kind="stable").reset_index(drop=True)

    if "regular_idr" in df:
        regular = pd.to_numeric(df["regular_idr"], errors="coerce")
    else:
        regular = pd.Series(np.nan, index=df.index)
    reconstructed = df["price_idr"] / (1 - df["discount_pct"].clip(upper=99.9) / 100)
    df["price_normal"] = regular.where(regular > 0, reconstructed)
    df["price_normal"] = df["price_normal"].where(df["price_normal"] > 0, df["price_idr"])
    df["price_normal"] = df["price_normal"].clip(lower=1_000, upper=10_000_000)
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["dayofweek"] = df["date"].dt.dayofweek
    df["has_discount"] = (df["discount_pct"] > 0).astype(int)
    df["price_tier"] = df["price_normal"].map(price_tier)

    if "release_date" in df:
        released = pd.to_datetime(df["release_date"], errors="coerce", dayfirst=True)
        age = (df["date"] - released).dt.days / 365.25
        df["game_age_years"] = age.clip(0, 30)
    else:
        df["game_age_years"] = np.nan
    if "__source_game_age" in df:
        df["game_age_years"] = df["game_age_years"].fillna(df["__source_game_age"])
        df = df.drop(columns="__source_game_age")
    # The current ITAD snapshot does not include release dates for every game.
    # Keep the feature populated with the documented neutral fallback.
    df["game_age_years"] = df["game_age_years"].fillna(3.0)

    if "recommendations" in df:
        recs = pd.to_numeric(df["recommendations"], errors="coerce")
        df["log_recommendations"] = np.log1p(recs.clip(lower=0))
    elif "log_recommendations" in df:
        df["log_recommendations"] = pd.to_numeric(df["log_recommendations"], errors="coerce")
    else:
        df["log_recommendations"] = 0.0
    # Recommendation counts are absent from this snapshot, so use zero until
    # that metadata is collected rather than passing an all-missing feature.
    df["log_recommendations"] = df["log_recommendations"].fillna(0.0)

    # Derive every time-dependent feature strictly from records before this row.
    for _, indices in df.groupby("app_id", sort=False).groups.items():
        g = df.loc[indices]
        prev_discount = g["discount_pct"].shift(1)
        prev_date = g["date"].where(g["has_discount"].eq(1)).ffill().shift(1)
        df.loc[indices, "days_since_last_discount"] = (
            (g["date"] - prev_date).dt.days.fillna(365).clip(0, 1000).to_numpy()
        )
        prior_discount = g["discount_pct"].shift(1)
        df.loc[indices, "hist_max_discount"] = prior_discount.expanding().max().to_numpy()
        df.loc[indices, "hist_median_discount"] = prior_discount.expanding().median().to_numpy()
        df.loc[indices, "discount_frequency"] = g["has_discount"].shift(1).expanding().mean().to_numpy()
        prior_price = g["price_normal"].shift(1)
        df.loc[indices, "rolling_mean_30"] = prior_price.rolling(30, min_periods=1).mean().to_numpy()
        df.loc[indices, "rolling_min_30"] = prior_price.rolling(30, min_periods=1).min().to_numpy()
        df.loc[indices, "rolling_max_30"] = prior_price.rolling(30, min_periods=1).max().to_numpy()
        df.loc[indices, "lag_price_7"] = g["price_normal"].shift(7).to_numpy()
        df.loc[indices, "lag_discount_7"] = prev_discount.shift(6).to_numpy()

    return df


def _scores(y, prediction):
    return {
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
        "r2": float(r2_score(y, prediction)),
    }


def train_models(df: pd.DataFrame, train_ratio: float = 0.8):
    """Fit models and baselines on earlier dates; evaluate only on later dates."""
    data = df.sort_values(["date", "app_id"], kind="stable").reset_index(drop=True)
    split = max(1, min(len(data) - 1, int(len(data) * train_ratio)))
    cutoff = data.loc[split, "date"]
    train = data[data["date"] < cutoff].copy()
    test = data[data["date"] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("Tidak cukup tanggal berbeda untuk membuat train/test time split.")

    price_imp = SimpleImputer(strategy="median")
    xtr = price_imp.fit_transform(train[PRICE_FEATURES])
    xte = price_imp.transform(test[PRICE_FEATURES])
    price_model = RandomForestRegressor(
        n_estimators=300, max_depth=15, min_samples_leaf=3,
        random_state=42, n_jobs=-1,
    ).fit(xtr, train["price_idr"])
    price_pred = price_model.predict(xte)
    price_metrics = _scores(test["price_idr"], price_pred)

    lr = LinearRegression().fit(xtr, train["price_idr"])
    dt_reg = DecisionTreeRegressor(max_depth=8, random_state=42).fit(xtr, train["price_idr"])
    price_metrics["baseline_linear_regression"] = _scores(test["price_idr"], lr.predict(xte))
    price_metrics["baseline_decision_tree"] = _scores(test["price_idr"], dt_reg.predict(xte))

    disc_imp = SimpleImputer(strategy="median")
    dtr = disc_imp.fit_transform(train[DISCOUNT_FEATURES])
    dte = disc_imp.transform(test[DISCOUNT_FEATURES])
    disc_model = HistGradientBoostingClassifier(
        max_iter=300, max_depth=5, learning_rate=0.05, random_state=42,
    ).fit(dtr, train["has_discount"])
    disc_prob = disc_model.predict_proba(dte)[:, 1]
    auc = float(roc_auc_score(test["has_discount"], disc_prob)) if test["has_discount"].nunique() > 1 else float("nan")
    dt_clf = DecisionTreeClassifier(max_depth=5, random_state=42).fit(dtr, train["has_discount"])
    dt_prob = dt_clf.predict_proba(dte)[:, 1]
    dt_auc = float(roc_auc_score(test["has_discount"], dt_prob)) if test["has_discount"].nunique() > 1 else float("nan")
    discount_metrics = {"auc": auc, "baseline_decision_tree_auc": dt_auc}

    price_bundle = {
        "model_version": MODEL_VERSION, "model": price_model,
        "imputer": price_imp, "features": PRICE_FEATURES,
        "metrics": price_metrics,
    }
    discount_bundle = {
        "model_version": MODEL_VERSION, "model": disc_model,
        "imputer": disc_imp, "features": DISCOUNT_FEATURES,
        "metrics": discount_metrics,
    }
    split_info = {"train_rows": len(train), "test_rows": len(test),
                  "cutoff_date": cutoff.strftime("%Y-%m-%d"),
                  "train_start": train["date"].min().strftime("%Y-%m-%d"),
                  "train_end": train["date"].max().strftime("%Y-%m-%d"),
                  "test_end": test["date"].max().strftime("%Y-%m-%d"),
                  "protocol": "chronological one-record-ahead evaluation; test features use only earlier observed records",
                  "limitations": [
                      "This holdout is not a simulation of the complete 12-month recommendation horizon.",
                      "Price evaluation is conditional on the regular price recorded for each test row.",
                      "Recommendation counts are a current metadata snapshot, not historical snapshots.",
                  ]}
    return price_bundle, discount_bundle, split_info


def predict_game(price_bundle, discount_bundle, game_df: pd.DataFrame, now=None):
    """Predict monthly observed price and discount probability for one game."""
    if game_df.empty:
        raise ValueError("Game tidak memiliki catatan harga.")
    now = now or datetime.now(WIB)
    if now.tzinfo is not None:
        now = now.astimezone(WIB)
    game_df = game_df.sort_values("date", kind="stable")
    base = game_df.iloc[-1]
    regular = float(base.get("price_normal", base["price_idr"]))
    current = float(base["price_idr"])
    current_disc = float(base.get("discount_pct", 0))
    months = []
    rows = []
    for offset in range(12):
        year_delta, month_index = divmod(now.month - 1 + offset, 12)
        year, month = now.year + year_delta, month_index + 1
        months.append(f"{MONTH_NAMES[month_index]} {year}")
        age = float(base.get("game_age_years", 3.0)) + offset / 12
        row = {
            "price_normal": regular, "month": month, "year": year,
            "dayofweek": datetime(year, month, 1).weekday(),
            "rolling_mean_30": base.get("rolling_mean_30", np.nan),
            "rolling_min_30": base.get("rolling_min_30", np.nan),
            "rolling_max_30": base.get("rolling_max_30", np.nan),
            "lag_price_7": base.get("lag_price_7", np.nan),
            "price_tier": price_tier(regular),
            "hist_max_discount": base.get("hist_max_discount", np.nan),
            "hist_median_discount": base.get("hist_median_discount", np.nan),
            "discount_frequency": base.get("discount_frequency", np.nan),
            "days_since_last_discount": base.get("days_since_last_discount", 365),
            "game_age_years": age,
            "log_recommendations": base.get("log_recommendations", np.nan),
            "lag_discount_7": base.get("lag_discount_7", np.nan),
        }
        rows.append(row)
    future = pd.DataFrame(rows)
    x_price = price_bundle["imputer"].transform(future[price_bundle["features"]])
    x_disc = discount_bundle["imputer"].transform(future[discount_bundle["features"]])
    prices = np.maximum(0, price_bundle["model"].predict(x_price))
    probabilities = discount_bundle["model"].predict_proba(x_disc)[:, 1]
    discounts = np.clip((1 - prices / max(regular, 1)) * 100, 0, 100).round(1).tolist()

    # Chronological order makes the first minimum the shortest wait.
    best_idx = int(np.argmin(prices))
    # Keep the API score as a relative price indicator only.
    pmin, pmax = float(prices.min()), float(prices.max())
    price_norm = np.ones_like(prices) if pmax == pmin else 1 - (prices - pmin) / (pmax - pmin)
    best_price = float(prices[best_idx])
    savings = max(0.0, (current - best_price) / current * 100) if current > 0 else 0.0
    wait = best_idx
    if savings <= 5 or wait == 0:
        verdict, label = "BELI_SEKARANG", "Beli Sekarang"
    elif savings >= 20:
        verdict, label = "TUNGGU_EVENT", f"Tunggu hingga {months[best_idx]}"
    else:
        verdict, label = "TUNGGU_SEBENTAR", "Tunggu Sebentar"
    return {
        "game_name": str(base.get("game_name", "Game")), "months": months,
        "pred_prices": prices.tolist(), "pred_disc_pcts": discounts,
        "disc_prob": probabilities.tolist(), "score": price_norm.tolist(),
        "best_idx": best_idx, "best_price": best_price,
        "best_disc": discounts[best_idx], "regular_price": regular,
        "current_price": current, "current_disc": current_disc,
        "current_date": str(pd.Timestamp(base["date"]).date()),
        "cur_month": now.month,
        "savings_pct": float(savings), "months_to_wait": int(wait),
        "verdict": verdict, "verdict_label": label,
        "verdict_reason": (
            f"Prediksi harga terendah pada {months[best_idx]}. "
            + ("Harga terakhir sudah sama atau lebih murah." if current <= best_price
               else f"Potensi hemat {savings:.1f}% dibanding harga terakhir.")
        ),
        "game_df": game_df,
    }
