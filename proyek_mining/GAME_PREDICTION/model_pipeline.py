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
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, roc_auc_score,
                             accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

MODEL_VERSION = "steam-price-discount-v2"
PRICE_FEATURES = [
    "price_normal", "month", "year", "dayofweek", "rolling_mean_30",
    "rolling_min_30", "rolling_max_30", "lag_price_7", "price_tier",
    "hist_max_discount", "hist_median_discount", "discount_frequency",
    "days_since_last_discount", "game_age_years", "previous_discount_pct",
]
DISCOUNT_FEATURES = [
    "month", "year", "dayofweek", "rolling_mean_30", "rolling_min_30",
    "lag_discount_7", "price_tier", "hist_max_discount",
    "hist_median_discount", "discount_frequency", "days_since_last_discount",
    "game_age_years", "previous_discount_pct",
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
        released = pd.to_datetime(df["release_date"], format="mixed", errors="coerce")
        df["game_age_years"] = ((df["date"] - released).dt.days / 365.25).clip(lower=0)
    else:
        df["game_age_years"] = np.nan
    df["previous_discount_pct"] = df.groupby("app_id")["discount_pct"].shift()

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


def classification(y, prob):
    pred = np.asarray(prob) >= .5
    return {
        "rows": len(y),
        "auc": float(roc_auc_score(y, prob)) if y.nunique() == 2 else None,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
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

    price_imp = SimpleImputer(strategy="median", keep_empty_features=True)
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

    disc_imp = SimpleImputer(strategy="median", keep_empty_features=True)
    dtr = disc_imp.fit_transform(train[DISCOUNT_FEATURES])
    dte = disc_imp.transform(test[DISCOUNT_FEATURES])
    disc_model = HistGradientBoostingClassifier(
        max_iter=300, max_depth=5, learning_rate=0.05, early_stopping=False, random_state=42,
    ).fit(dtr, train["has_discount"])
    disc_prob = disc_model.predict_proba(dte)[:, 1]
    dt_clf = DecisionTreeClassifier(max_depth=5, random_state=42).fit(dtr, train["has_discount"])
    dt_prob = dt_clf.predict_proba(dte)[:, 1]
    y = test["has_discount"]
    previous = test["previous_discount_pct"]
    flip = previous.eq(0).astype(float).where(previous.notna(), train["has_discount"].mean())
    discount_metrics = classification(y, disc_prob)
    dt = classification(y, dt_prob)
    discount_metrics.update(baseline_decision_tree_auc=dt["auc"], decision_tree=dt,
                            reversal=classification(y, flip))
    for name, mask in [("first_record", previous.isna()), ("with_history", previous.notna())]:
        if mask.any():
            discount_metrics[name] = classification(y[mask], disc_prob[mask])
            discount_metrics[name]["reversal"] = classification(y[mask], flip[mask])
            price_metrics[name] = _scores(test.loc[mask, "price_idr"], price_pred[mask])
    price_metrics["macro_game_mae"] = float(
        (test.price_idr - price_pred).abs().groupby(test.app_id).mean().mean())
    price_metrics["mae_by_discount"] = {
        str(k): float(v) for k, v in (test.price_idr-price_pred).abs().groupby(y).mean().items()
    }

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
                      "Undated recommendation counts excluded. Missing ages imputed from training only.",
                  ]}
    return price_bundle, discount_bundle, split_info


# Forecasts use a frozen snapshot and calendar targets, never the next event label.
MONTH_FEATURES = ["price_normal", "discount_pct", "history_count", "mean_cut",
                  "max_cut", "discount_share", "age_at_origin", "days_since_change",
                  "target_month", "horizon", "days_ahead"]


def snapshot(data, origin):
    known = data.loc[data.date <= origin].sort_values("date", kind="stable")
    groups = known.groupby("app_id")
    state = groups.tail(1).set_index("app_id").copy()
    state["history_count"] = groups.size()
    state["mean_cut"] = groups.discount_pct.mean()
    state["max_cut"] = groups.discount_pct.max()
    state["discount_share"] = groups.has_discount.mean()
    state["days_since_change"] = (origin - state.date).dt.days
    state["age_at_origin"] = state.game_age_years + state.days_since_change / 365.25
    return state


def calendar_inputs(state, origin, horizon):
    target = origin.to_period("M").start_time + pd.DateOffset(months=horizon)
    return state.assign(target_month=target.month, horizon=horizon,
                        days_ahead=(target-origin).days)[MONTH_FEATURES]


def calendar_training(data, through):
    # A recorded quote is assumed to persist until replaced.
    data = data[data.date <= through]
    starts = pd.date_range(data.date.min(), through, freq="MS")
    samples = []
    for start in starts:
        for origin in (start, start + pd.Timedelta(days=14)):
            if origin >= through:
                continue
            state = snapshot(data, origin)
            for h in range(1, 12):
                target = start + pd.DateOffset(months=h)
                if target > through:
                    break
                actual = data[data.date <= target].drop_duplicates("app_id", keep="last").set_index("app_id")
                features = calendar_inputs(state, origin, h)
                features["ratio"] = actual.price_idr.reindex(state.index) / state.price_normal
                features["sale"] = actual.has_discount.reindex(state.index)
                samples.append(features)
    if not samples:
        raise ValueError("Riwayat tidak cukup untuk pelatihan bulanan.")
    samples = pd.concat(samples, ignore_index=True)
    if samples.sale.nunique() < 2:
        raise ValueError("Pelatihan bulanan membutuhkan kedua kelas diskon.")
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    x = imp.fit_transform(samples[MONTH_FEATURES])
    rf = RandomForestRegressor(n_estimators=120, max_depth=12, min_samples_leaf=8,
                               random_state=42, n_jobs=-1).fit(x, samples.ratio)
    gb = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=.05,
                                         early_stopping=False, random_state=42).fit(x, samples.sale)
    return imp, rf, gb, int(samples.horizon.max())


def calendar_predict(models, state, origin):
    imp, rf, gb, _ = models
    inputs = pd.concat([calendar_inputs(state, origin, h) for h in range(1, 12)])
    x = imp.transform(inputs)
    projected = rf.predict(x).reshape(11, -1).T * state.price_normal.to_numpy()[:, None]
    probs = gb.predict_proba(x)[:, 1].reshape(11, -1).T
    return (np.column_stack([state.price_idr, projected]),
            np.column_stack([state.has_discount, probs]))


def choose_month(prices):
    best = prices.argmin(axis=1)
    minimum = prices.min(axis=1)
    saving = np.maximum(0, 1 - minimum / np.maximum(prices[:, 0], 1))
    return best, np.where(minimum >= prices[:, 0] * .95, 0, best), saving * 100


def calendar_backtest(data):
    """Last complete 12 calendar months. Freeze at the first day's closing quote."""
    origin = data.date.max().to_period("M").start_time - pd.DateOffset(months=12)
    models = calendar_training(data, origin - pd.Timedelta(days=1))
    state = snapshot(data, origin)
    # Require the same minimum two prior dates as the web app.
    eligible = state.history_count - state.date.eq(origin).astype(int) >= 2
    excluded = int((~eligible).sum())
    state = state.loc[eligible]
    if state.empty:
        raise ValueError("Tidak ada game dengan dua tanggal riwayat sebelum simulasi.")
    prices, probs = calendar_predict(models, state, origin)
    best, chosen, _ = choose_month(prices)
    truth = [snapshot(data, origin + pd.DateOffset(months=h)).reindex(state.index)
             for h in range(12)]
    actual = np.column_stack([q.price_idr for q in truth])
    labels = np.column_stack([q.has_discount for q in truth])
    paid = actual[np.arange(len(state)), chosen]
    saved = actual[:, 0] - paid
    y = pd.Series(labels[:, 1:].ravel())
    persistence = np.repeat(actual[:, :1], 11, axis=1)
    return {
        "origin": str(origin.date()), "last_target": str((origin + pd.DateOffset(months=11)).date()),
        "games": len(state), "excluded_short_history": excluded, "max_training_horizon": models[3],
        "protocol": "Frozen first-day quote plus 11 month starts. Carry last recorded price forward. No updates during forecast.",
        "forecast_price": _scores(actual[:, 1:].ravel(), prices[:, 1:].ravel()),
        "unchanged_price": _scores(actual[:, 1:].ravel(), persistence.ravel()),
        "forecast_discount": classification(y, probs[:, 1:].ravel()),
        "unchanged_discount": classification(y, np.repeat(labels[:, 0], 11)),
        "best_month_hit_rate": float((actual[np.arange(len(state)), best] == actual.min(axis=1)).mean()),
        "buy_now_mean": float(actual[:, 0].mean()), "policy_mean": float(paid.mean()),
        "always_wait_one_month_mean": float(actual[:, 1].mean()),
        "median_saved": float(np.median(saved)),
        "horizons": [
            {"months_ahead": h, "mae": float(mean_absolute_error(actual[:, h], prices[:, h])),
             "discount": classification(pd.Series(labels[:, h]), probs[:, h])}
            for h in range(1, 12)
        ],
        "oracle_mean": float(actual.min(axis=1).mean()), "mean_saved": float(saved.mean()),
        "waited": int((chosen > 0).sum()), "cheaper": int((saved > 0).sum()),
        "same": int((saved == 0).sum()), "more_expensive": int((saved < 0).sum()),
    }


def predict_game(price_bundle, discount_bundle, game_df: pd.DataFrame, now=None):
    """Predict monthly observed price and discount probability for one game."""
    if game_df.empty:
        raise ValueError("Game tidak memiliki catatan harga.")
    now = now or datetime.now(WIB)
    if now.tzinfo is not None:
        now = now.astimezone(WIB)
    game_df = game_df.sort_values("date", kind="stable")
    origin = pd.Timestamp(now.date())
    state = snapshot(game_df, origin)
    if state.empty:
        raise ValueError("Tidak ada riwayat sebelum tanggal prediksi.")
    base = state.iloc[0]
    current, regular = float(base.price_idr), float(base.price_normal)
    current_disc = float(base.discount_pct)
    dates = [origin] + list(pd.date_range(origin + pd.offsets.MonthBegin(1), periods=11, freq="MS"))
    months = [f"{MONTH_NAMES[d.month-1]} {d.year}" for d in dates]
    models = (*price_bundle["calendar"], discount_bundle["calendar"], price_bundle["max_horizon"])
    values, chances = calendar_predict(models, state, origin)
    best, decisions, savings_pct = choose_month(values)
    prices, probabilities = values[0], chances[0]
    best_idx, savings = int(best[0]), float(savings_pct[0])
    discounts = np.clip((1 - prices / max(regular, 1)) * 100, 0, 100).round(1).tolist()
    discounts[0] = current_disc
    # Keep the API score as a relative price indicator only.
    pmin, pmax = float(prices.min()), float(prices.max())
    price_norm = np.ones_like(prices) if pmax == pmin else 1 - (prices - pmin) / (pmax - pmin)
    best_price = float(prices[best_idx])
    wait = best_idx
    if decisions[0] == 0:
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
        "cur_month": now.month, "target_dates": [str(d.date()) for d in dates],
        "savings_pct": float(savings), "months_to_wait": int(wait),
        "verdict": verdict, "verdict_label": label,
        "verdict_reason": (
            f"Prediksi harga terendah pada {months[best_idx]}. "
            + ("Harga terakhir sudah sama atau lebih murah." if current <= best_price
               else f"Potensi hemat {savings:.1f}% dibanding harga terakhir.")
        ),
        "game_df": game_df,
    }
