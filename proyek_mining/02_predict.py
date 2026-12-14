"""Predict monthly Steam prices using the trained project model bundles."""

import argparse
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from model_pipeline import MODEL_VERSION, build_features, predict_game


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulasi offline harga dan peluang diskon game Steam")
    parser.add_argument("--game", default=None, help="Nama game (pencarian sebagian didukung)")
    parser.add_argument("--dataset", default="ml_ready_steam_clean.csv")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    for filename in ("model_price_steam.joblib", "model_discount_steam.joblib", args.dataset):
        if not os.path.isfile(filename):
            raise FileNotFoundError(f"{filename} tidak ditemukan. Jalankan 01_train.py terlebih dahulu.")
    price_model = joblib.load("model_price_steam.joblib")
    discount_model = joblib.load("model_discount_steam.joblib")
    if (price_model.get("model_version") != MODEL_VERSION
            or discount_model.get("model_version") != MODEL_VERSION):
        raise ValueError("Bundle model belum diperbarui. Jalankan ulang 01_train.py.")
    data = build_features(pd.read_csv(args.dataset))

    if args.game:
        matches = data[data["game_name"].astype(str).str.contains(args.game, case=False, na=False, regex=False)]
        if matches.empty:
            raise ValueError(f"Game '{args.game}' tidak ditemukan di dataset.")
        app_id = int(matches.iloc[0]["app_id"])
    else:
        app_id = int(data["app_id"].value_counts().index[0])
    game = data[data["app_id"] == app_id].sort_values("date")
    origin = data.date.max()
    last = game.iloc[-1]
    print(f"Simulasi offline per {origin.date()} | {last.game_name}")
    print(f"Harga terakhir ({last.date.date()}): Rp{last.price_idr:,.0f} | "
          f"Harga normal: Rp{last.price_normal:,.0f}")
    if game.loc[game.date < origin, "date"].nunique() < 2:
        print("Riwayat kurang dari dua tanggal sebelumnya. Estimasi tidak tersedia.")
        return
    result = predict_game(price_model, discount_model, game, now=origin)
    print(f"{'Tanggal':<16} {'Estimasi harga':>17} {'P(diskon)':>12}")
    for i, target in enumerate(result["target_dates"][1:], 1):
        marker = "  <- estimasi minimum" if i == result["best_idx"] else ""
        print(f"{target:<16} Rp{result['pred_prices'][i]:>14,.0f} "
              f"{result['disc_prob'][i]:>11.1%}{marker}")
    print(f"Simulasi: {result['verdict_label']} - {result['verdict_reason']}")

    if not args.no_plot:
        fig, price_ax = plt.subplots(figsize=(12, 5))
        price_ax.plot(result["months"], result["pred_prices"], marker="o", color="#2e8b57")
        price_ax.set_ylabel("Harga (IDR), titik pertama dari riwayat")
        price_ax.tick_params(axis="x", rotation=30)
        prob_ax = price_ax.twinx()
        prob_ax.plot(result["months"][1:], result["disc_prob"][1:], marker=".", color="#e09b2d", alpha=0.8)
        prob_ax.set_ylabel("P(diskon)")
        price_ax.set_title(f"Simulasi offline harga dan peluang diskon — {result['game_name']}")
        fig.tight_layout()
        fig.savefig("predict_report.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        print("Grafik tersimpan: predict_report.png")


if __name__ == "__main__":
    main()
