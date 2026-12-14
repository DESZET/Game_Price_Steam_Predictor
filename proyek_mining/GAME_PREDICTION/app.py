"""
app.py — Steam Price & Discount Predictor (price regression + discount classification)
FastAPI + Matplotlib + Modern Glassmorphism UI

Endpoints:
  GET /              → Web UI
  GET /api/games     → Game autocomplete
  GET /api/predict   → 12-month prediction & buy recommendation
  GET /api/validation→ Historical validation accuracy
  GET /api/charts    → Base64 Matplotlib charts
  GET /api/health    → Server status
"""

import os
import io
import base64
import traceback
from threading import Lock
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from model_pipeline import build_features, predict_game, MODEL_VERSION, WIB

# ── Paths ─────────────────────────────────────────────────────────────────────
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PRICE  = os.path.join(APP_DIR, "model_price_steam.joblib")
MODEL_DISC   = os.path.join(APP_DIR, "model_discount_steam.joblib")
DATASET_PATH = os.path.join(APP_DIR, "ml_ready_steam_clean.csv")
PRICE_COL    = "price_idr"

# ── Fitur Model Dua Tahap ─────────────────────────────────────────────────────
DARK  = "#0d1117"; PANEL = "#161b22"
BLUE  = "#388bfd"; GREEN = "#2ea043"; RED   = "#f85149"
AMBER = "#e3b341"; WHITE = "#f0f6fc"; MUTED = "#8b949e"

# ── Global Assets ─────────────────────────────────────────────────────────────
_bundle_price = None
_bundle_disc  = None
_df           = None
_game_names   = []
_live_fetch_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_assets()
    except FileNotFoundError as e:
        print(f"[WARN] {e}")
    yield


app = FastAPI(title="Steam Price Predictor", version="6.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE LOGIC
# ══════════════════════════════════════════════════════════════════════════════
def load_assets():
    """Load only the same trained model bundles used by the CLI."""
    global _bundle_price, _bundle_disc, _df, _game_names
    if not os.path.isfile(DATASET_PATH):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATASET_PATH}")
    if not os.path.isfile(MODEL_PRICE) or not os.path.isfile(MODEL_DISC):
        raise FileNotFoundError("Model belum tersedia. Latih dengan 01_train.py dan salin bundle ke folder deploy.")
    _bundle_price = joblib.load(MODEL_PRICE)
    _bundle_disc = joblib.load(MODEL_DISC)
    if (_bundle_price.get("model_version") != MODEL_VERSION
            or _bundle_disc.get("model_version") != MODEL_VERSION):
        raise RuntimeError("Versi model tidak sesuai. Deploy ulang model hasil training terbaru.")
    _df = build_features(pd.read_csv(DATASET_PATH))
    _game_names = sorted(_df["game_name"].dropna().astype(str).unique().tolist())
    print(f"[INFO] Model {MODEL_VERSION} termuat; {len(_game_names)} game tersedia.")


def predict_12_months(app_id: int) -> dict:
    if _df is None or _bundle_price is None or _bundle_disc is None:
        raise RuntimeError("Model dan dataset belum dimuat.")
    game_df = _df[_df["app_id"] == int(app_id)]
    return predict_game(_bundle_price, _bundle_disc, game_df)


def get_model_accuracy(app_id: int) -> dict:
    # In-sample replay is not a valid accuracy estimate. Hide that old display;
    # report the chronological held-out metrics saved in the model bundles.
    return {"accuracy_available": False,
            "msg": "Gunakan metrik holdout berdasarkan split kronologis pada hasil training."}


# ══════════════════════════════════════════════════════════════════════════════
# MATPLOTLIB CHARTS
# ══════════════════════════════════════════════════════════════════════════════
def fig_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def make_price_chart(months, pred_prices, disc_prob, pred_disc_pcts, best_idx, current_price) -> str:
    pred_prices = np.asarray(pred_prices)
    disc_prob   = np.asarray(disc_prob)
    bar_colors  = [GREEN if i == best_idx else (AMBER if disc_prob[i] >= 0.5 else BLUE) for i in range(12)]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(PANEL)
    ax.set_title("Harga terakhir dan proyeksi 11 awal bulan berikutnya", color=WHITE, fontsize=11, pad=10, fontweight="bold")
    ax.tick_params(colors=MUTED, labelsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor("#30363d")
    ax.grid(axis="y", linestyle="--", alpha=0.2, color=MUTED)

    bars = ax.bar(months, pred_prices, color=bar_colors, edgecolor="#30363d", zorder=3)
    ax.set_ylabel("Harga Prediksi (IDR)", color=MUTED, fontsize=10)
    ax.tick_params(axis="x", rotation=40)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"Rp{x/1000:.0f}K"))

    if current_price:
        ax.axhline(current_price, color=RED, lw=1.8, linestyle="--",
                   label=f"Harga terakhir: Rp{current_price/1000:.0f}K")

    # Label harga dan % diskon di atas bar
    for i, (b, p, d) in enumerate(zip(bars, pred_prices, pred_disc_pcts)):
        clr = GREEN if i == best_idx else WHITE
        tag = f"Rp{p/1000:.0f}K\n(-{d}%)" if d > 0 else f"Rp{p/1000:.0f}K"
        ax.text(b.get_x() + b.get_width() / 2,
                b.get_height() + pred_prices.max() * 0.018,
                tag,
                ha="center", va="bottom", fontsize=7.5, color=clr,
                fontweight="700" if i == best_idx else "400", zorder=6)

    ax.annotate(f"TERENDAH\n{months[best_idx]}",
                xy=(best_idx, pred_prices[best_idx]),
                xytext=(0, 42), textcoords="offset points",
                color=GREEN, fontsize=9, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5))

    # P(Diskon) curve
    ax2 = ax.twinx()
    ax2.plot(range(1, 12), disc_prob[1:] * 100, color=AMBER, lw=2.2, marker="o", ms=5, zorder=5)
    ax2.fill_between(range(1, 12), disc_prob[1:] * 100, alpha=0.10, color=AMBER)
    ax2.set_ylabel("P(Diskon) %", color=AMBER, fontsize=9)
    ax2.tick_params(colors=AMBER, labelsize=8)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.set_ylim(0, 120)

    handles = [
        mpatches.Patch(facecolor=GREEN, label="Prediksi harga terendah"),
        mpatches.Patch(facecolor=AMBER, label="P(Diskon) >= 50%"),
        mpatches.Patch(facecolor=BLUE,  label="P(Diskon) < 50%"),
        plt.Line2D([0], [0], color=AMBER, lw=2, marker="o", label="P(Diskon) %"),
    ]
    if current_price:
        handles.append(plt.Line2D([0], [0], color=RED, lw=1.8, linestyle="--",
                                  label=f"Harga terakhir: Rp{current_price/1000:.0f}K"))
    ax.legend(handles=handles, loc="upper right", fontsize=7.5,
              facecolor="#161b22", edgecolor=MUTED, labelcolor=WHITE)

    plt.tight_layout()
    return fig_b64(fig)


def make_history_chart(game_df) -> str:
    fig, ax = plt.subplots(figsize=(11, 3.8))
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(PANEL)
    ax.set_title("Riwayat Harga Historis Game di Steam", color=WHITE, fontsize=11, pad=10, fontweight="bold")
    ax.tick_params(colors=MUTED, labelsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor("#30363d")
    ax.grid(axis="both", linestyle="--", alpha=0.2, color=MUTED)

    ax.plot(game_df["date"], game_df[PRICE_COL], color=BLUE, lw=1.8, zorder=3)
    ax.fill_between(game_df["date"], game_df[PRICE_COL], alpha=0.12, color=BLUE)

    # Titik harga terendah
    min_idx = game_df[PRICE_COL].idxmin()
    ax.scatter([game_df.loc[min_idx, "date"]], [game_df.loc[min_idx, PRICE_COL]],
               color=GREEN, zorder=5, s=90,
               label=f"Terendah: Rp{game_df.loc[min_idx, PRICE_COL]:,.0f}")

    # Periode diskon
    disc_mask = game_df["discount_pct"] > 0
    ax.fill_between(game_df["date"], game_df[PRICE_COL],
                    where=disc_mask, alpha=0.28, color=AMBER, label="Periode Diskon Aktif")

    ax.set_xlabel("Tanggal", color=MUTED)
    ax.set_ylabel("Harga (IDR)", color=MUTED)
    ax.tick_params(axis="x", rotation=30)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"Rp{x/1000:.0f}K"))
    ax.legend(fontsize=8, facecolor="#161b22", edgecolor=MUTED, labelcolor=WHITE)

    plt.tight_layout()
    return fig_b64(fig)


# ══════════════════════════════════════════════════════════════════════════════
# ON-DEMAND STEAM PRICE LOOKUP
# ══════════════════════════════════════════════════════════════════════════════
ITAD_API_KEY = os.getenv("ITAD_API_KEY", "")

def steam_search(query: str) -> dict:
    """Resolve a search term to a Steam app."""
    response = requests.get(
        "https://store.steampowered.com/api/storesearch/",
        params={"term": query, "l": "english", "cc": "ID"},
        headers={"User-Agent": "Mozilla/5.0"}, timeout=8,
    )
    response.raise_for_status()
    items = response.json().get("items", [])
    if not items:
        raise HTTPException(404, f"Game '{query}' tidak ditemukan di Steam.")
    exact = next((item for item in items
                  if str(item.get("name", "")).casefold() == query.strip().casefold()), None)
    item = exact or items[0]
    return {"app_id": int(item["id"]), "game_name": str(item["name"])}


def fetch_steam_price(app_id: int) -> dict:
    """Fetch the current Indonesian Steam Store price for an app."""
    response = requests.get(
        "https://store.steampowered.com/api/appdetails",
        params={"appids": int(app_id), "cc": "ID", "l": "english"},
        headers={"User-Agent": "Mozilla/5.0"}, timeout=8,
    )
    response.raise_for_status()
    payload = response.json().get(str(int(app_id)), {})
    if not payload.get("success"):
        raise ValueError("Steam tidak mengembalikan detail aplikasi.")
    data = payload.get("data", {})
    price = data.get("price_overview") or {}
    if not price:
        raise HTTPException(422, "Steam tidak menampilkan harga berbayar untuk judul ini.")
    if str(price.get("currency", "")).upper() != "IDR":
        raise ValueError("Steam mengembalikan mata uang selain IDR.")
    # Store API returns integer minor units; Indonesian Rupiah values are x100.
    final = float(price["final"]) / 100.0
    regular = float(price.get("initial", price["final"])) / 100.0
    if final <= 0 or regular <= 0:
        raise ValueError("Harga Steam tidak valid atau game gratis.")
    return {
        "price_idr": final,
        "regular_idr": regular,
        "discount_pct": float(price.get("discount_percent", 0)),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "release_date": data.get("release_date", {}).get("date"),
        "recommendations": data.get("recommendations", {}).get("total"),
    }


def fetch_itad_history(app_id: int, game_name: str) -> list[dict]:
    """Fetch optional Indonesian Steam history for titles outside the dataset."""
    if not ITAD_API_KEY:
        return []
    try:
        lookup = requests.get(
            "https://api.isthereanydeal.com/games/lookup/v1",
            params={"key": ITAD_API_KEY, "appid": app_id}, timeout=8,
        )
        lookup.raise_for_status()
        lookup_data = lookup.json()
        game_id = lookup_data.get("game", {}).get("id") if lookup_data.get("found") else None
        if not game_id:
            return []
        since = (datetime.now(timezone.utc) - timedelta(days=1800)).strftime("%Y-%m-%dT%H:%M:%SZ")
        history = requests.get(
            "https://api.isthereanydeal.com/games/history/v2",
            params={"key": ITAD_API_KEY, "id": game_id, "country": "ID", "shops": 61, "since": since},
            timeout=10,
        )
        history.raise_for_status()
        rows = []
        for record in history.json():
            deal = record.get("deal", {})
            price = deal.get("price", {})
            regular = deal.get("regular", {})
            if price.get("amount") is None or str(price.get("currency", "")).upper() != "IDR":
                continue
            rows.append({
                "app_id": int(app_id), "game_name": game_name,
                "date": str(record.get("timestamp", ""))[:10],
                "price_idr": float(price["amount"]),
                "regular_idr": float(regular.get("amount") or price["amount"]),
                "discount_pct": float(deal.get("cut", 0)), "shop": "Steam",
            })
        return rows
    except Exception as exc:
        print(f"[WARN] ITAD history unavailable for {app_id}: {type(exc).__name__}")
        return []


def get_game_context(query: str) -> tuple[pd.DataFrame, dict]:
    """Build a causal history frame, refreshing the Steam price on every request."""
    if _df is None:
        raise HTTPException(503, "Dataset belum dimuat.")
    game_name = query.strip()
    if not game_name:
        raise HTTPException(422, "Masukkan nama game.")
    local_rows = _df[_df["game_name"].astype(str).str.casefold() == game_name.casefold()]
    if local_rows.empty:
        partial = _df[_df["game_name"].astype(str).str.contains(game_name, case=False, na=False, regex=False)]
        if not partial.empty and len(partial["app_id"].unique()) == 1:
            local_rows = partial

    if not local_rows.empty:
        app_id = int(local_rows["app_id"].iloc[0])
        resolved_name = str(local_rows["game_name"].iloc[-1])
        history_rows = local_rows.to_dict(orient="records")
    else:
        match = steam_search(game_name)
        app_id, resolved_name = match["app_id"], match["game_name"]
        history_rows = _df[_df.app_id == app_id].to_dict(orient="records")

    # The browser requests a combined response, so serialize concurrent app-level
    # cache updates and avoid overlapping calls to Steam/ITAD.
    with _live_fetch_lock:
        live_price = None
        try:
            live_price = fetch_steam_price(app_id)
        except HTTPException:
            raise
        except Exception as exc:
            print(f"[WARN] Steam live price unavailable for {app_id}: {exc}")
        if not history_rows:
            history_rows = fetch_itad_history(app_id, resolved_name)

    today = datetime.now(WIB).date().isoformat()
    if live_price:
        today = datetime.fromisoformat(live_price["fetched_at"]).astimezone(WIB).date().isoformat()
    daily = {}
    for row in history_rows:
        day = str(row["date"])[:10]
        if day > today or (live_price and day == today) or not 0 < row["price_idr"] <= 5_000_000:
            continue
        if day not in daily or row["price_idr"] < daily[day]["price_idr"]:
            daily[day] = row
    rows = list(daily.values())
    history_count = len(rows)
    if live_price:
        rows.append({
            "app_id": app_id, "game_name": resolved_name,
            "date": today,
            "price_idr": live_price["price_idr"],
            "regular_idr": live_price["regular_idr"],
            "discount_pct": live_price["discount_pct"], "shop": "Steam",
            "release_date": live_price.get("release_date") or daily.get(max(daily, default=""), {}).get("release_date"),
        })
    if not rows:
        raise HTTPException(502, "Harga live Steam gagal diambil dan tidak ada riwayat lokal.")

    try:
        # Same causal feature builder as model training; do not hand-build live features.
        game_frame = build_features(pd.DataFrame(rows))
    except Exception as exc:
        print(f"[ERROR] Feature preparation failed for {app_id}: {exc}")
        raise HTTPException(500, "Data harga game tidak dapat diproses oleh model.") from exc
    if game_frame.empty:
        raise HTTPException(422, "Game tidak memiliki data harga yang dapat diprediksi.")

    freshness = {
        "current_price_source": "steam_store" if live_price else "historical_dataset",
        "price_fetched_at": live_price.get("fetched_at") if live_price else None,
        "live_price_available": bool(live_price),
        "live_price_warning": None if live_price else
            "Harga Steam live tidak tersedia; harga historis terakhir yang ditampilkan.",
        "history_rows": history_count,
        "history_available": history_count > 1,
    }
    return game_frame, freshness


def make_prediction(query: str) -> tuple[dict, pd.DataFrame]:
    game_frame, freshness = get_game_context(query)
    result = predict_game(_bundle_price, _bundle_disc, game_frame)
    result.pop("game_df", None)
    result.update(freshness)
    if not freshness["live_price_available"] or not freshness["history_available"]:
        result.update(verdict="DATA_TERBATAS", verdict_label="Rekomendasi belum tersedia",
                      verdict_reason="Perlu harga Steam terkini dan minimal dua tanggal riwayat.",
                      savings_pct=None, months_to_wait=None, best_idx=None, best_price=None,
                      best_disc=None, pred_prices=[], pred_disc_pcts=[], disc_prob=[],
                      months=[], score=[], target_dates=[])
    return result, game_frame


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/api/games")
def api_games(q: Optional[str] = Query(None)):
    if _df is None:
        raise HTTPException(503, "Model belum dimuat")
    if q:
        filtered = [g for g in _game_names if q.lower() in g.lower()]
        if len(filtered) < 5 and len(q.strip()) >= 3:
            try:
                url_search = f"https://store.steampowered.com/api/storesearch/?term={requests.utils.quote(q)}&l=english&cc=ID"
                r = requests.get(url_search, headers={"User-Agent": "Mozilla/5.0"}, timeout=3)
                if r.status_code == 200:
                    for item in r.json().get("items", []):
                        nm = item.get("name")
                        if nm and nm not in filtered:
                            filtered.append(nm)
            except Exception:
                pass
        return JSONResponse({"games": filtered[:50]})
    return JSONResponse({"games": _game_names[:200]})


@app.get("/api/predict")
def api_predict(game: str = Query(...)):
    if _df is None or _bundle_price is None or _bundle_disc is None:
        raise HTTPException(503, "Model belum dimuat")
    try:
        res, _ = make_prediction(game)
        return JSONResponse(res)
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": str(e)})


@app.get("/api/validation")
def api_validation(game: str = Query(...)):
    if _df is None or _bundle_price is None or _bundle_disc is None:
        raise HTTPException(503, "Model belum dimuat")
    return JSONResponse(get_model_accuracy(0))


def render_charts(result, frame):
    price_chart = None
    if result["months"]:
        price_chart = make_price_chart(
            result["months"], result["pred_prices"], result["disc_prob"],
            result["pred_disc_pcts"], result["best_idx"], result["current_price"]
        )
    return {"price_chart": price_chart, "history_chart": make_history_chart(frame)}


@app.get("/api/charts")
def api_charts(game: str = Query(...)):
    result, frame = make_prediction(game)
    return JSONResponse(render_charts(result, frame))


@app.get("/api/results")
def api_results(game: str = Query(...)):
    result, frame = make_prediction(game)
    return JSONResponse({
        "prediction": result,
        "charts": render_charts(result, frame),
        "validation": get_model_accuracy(0),
    }, headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health():
    ready = _df is not None and _bundle_price is not None and _bundle_disc is not None
    return JSONResponse(status_code=200 if ready else 503, content={
        "status": "ok" if ready else "not_ready",
        "model_loaded": _bundle_price is not None and _bundle_disc is not None,
        "dataset_loaded": _df is not None,
        "game_count": len(_game_names),
    })


# ══════════════════════════════════════════════════════════════════════════════
# HTML UI (PREMIUM STEAM AESTHETICS)
# ══════════════════════════════════════════════════════════════════════════════
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Steam Price Predictor — Kapan Waktu Terbaik Beli?</title>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&family=JetBrains+Mono:wght@400;600&family=Rajdhani:wght@500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg-dark: #090d16;
    --card-bg: rgba(22, 27, 34, 0.75);
    --border: rgba(48, 54, 61, 0.6);
    --border-hover: #58a6ff;
    --accent: #58a6ff;
    --accent-glow: rgba(88, 166, 255, 0.25);
    --green: #3fb950;
    --green-glow: rgba(63, 185, 80, 0.2);
    --amber: #d29922;
    --amber-glow: rgba(210, 153, 34, 0.2);
    --red: #f85149;
    --text-primary: #f0f6fc;
    --text-muted: #8b949e;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background-color: var(--bg-dark);
    background-image: 
      radial-gradient(at 0% 0%, rgba(56, 139, 253, 0.12) 0px, transparent 50%),
      radial-gradient(at 100% 100%, rgba(46, 160, 67, 0.08) 0px, transparent 50%);
    color: var(--text-primary);
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }

  header {
    padding: 24px 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--border);
    background: rgba(13, 17, 23, 0.85);
    backdrop-filter: blur(12px);
    position: sticky;
    top: 0;
    z-index: 100;
  }

  .logo-wrap {
    display: flex;
    align-items: center;
    gap: 14px;
  }
  .logo-icon {
    font-size: 28px;
    background: linear-gradient(135deg, #1f6feb, #58a6ff);
    padding: 8px 12px;
    border-radius: 12px;
    box-shadow: 0 4px 16px rgba(31, 111, 235, 0.35);
  }
  .logo-title h1 {
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: -0.5px;
  }
  .logo-title span {
    font-size: 0.8rem;
    color: var(--text-muted);
    font-weight: 400;
  }

  .header-badge {
    background: rgba(88, 166, 255, 0.1);
    border: 1px solid rgba(88, 166, 255, 0.3);
    color: var(--accent);
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.5px;
  }

  main {
    max-width: 1100px;
    width: 100%;
    margin: 0 auto;
    padding: 36px 20px;
    flex: 1;
  }

  /* ── Search bar ── */
  .search-container {
    margin-bottom: 30px;
  }
  .search-wrap {
    display: flex;
    gap: 12px;
    position: relative;
  }
  .search-input-wrap {
    flex: 1;
    position: relative;
  }
  #searchInput {
    width: 100%;
    background: rgba(22, 27, 34, 0.85);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 20px 16px 52px;
    color: var(--text-primary);
    font-size: 1rem;
    outline: none;
    transition: all 0.25s ease;
    backdrop-filter: blur(8px);
  }
  #searchInput:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px var(--accent-glow);
  }
  .search-icon {
    position: absolute;
    left: 18px;
    top: 50%;
    transform: translateY(-50%);
    color: var(--text-muted);
    font-size: 1.1rem;
  }

  #suggestions {
    position: absolute;
    top: calc(100% + 8px);
    left: 0;
    right: 0;
    background: #161b22;
    border: 1px solid var(--border);
    border-radius: 12px;
    max-height: 320px;
    overflow-y: auto;
    z-index: 150;
    display: none;
    box-shadow: 0 12px 30px rgba(0,0,0,0.5);
  }
  #suggestions.open { display: block; }
  .sg {
    padding: 12px 18px;
    cursor: pointer;
    font-size: 0.92rem;
    color: var(--text-primary);
    border-bottom: 1px solid rgba(48, 54, 61, 0.3);
    transition: background 0.15s;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .sg:hover, .sg.active {
    background: rgba(88, 166, 255, 0.15);
    color: #fff;
  }

  .btn-predict {
    background: linear-gradient(135deg, #1f6feb, #238636);
    color: #fff;
    border: none;
    border-radius: 14px;
    padding: 0 32px;
    font-size: 0.95rem;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.25s ease;
    box-shadow: 0 4px 16px rgba(35, 134, 54, 0.3);
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .btn-predict:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(35, 134, 54, 0.5);
  }

  .quick-tags {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 14px;
    flex-wrap: wrap;
  }
  .quick-tags span {
    font-size: 0.78rem;
    color: var(--text-muted);
  }
  .qtag {
    background: rgba(33, 38, 45, 0.8);
    border: 1px solid var(--border);
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.76rem;
    color: var(--text-muted);
    cursor: pointer;
    transition: all 0.2s;
  }
  .qtag:hover {
    border-color: var(--accent);
    color: var(--text-primary);
    background: rgba(88, 166, 255, 0.1);
  }

  /* ── Empty state ── */
  #emptyState {
    text-align: center;
    padding: 80px 20px;
    color: var(--text-muted);
  }
  #emptyState .icon {
    font-size: 64px;
    margin-bottom: 16px;
    filter: drop-shadow(0 4px 12px rgba(88, 166, 255, 0.2));
  }
  #emptyState h2 {
    color: var(--text-primary);
    font-size: 1.3rem;
    margin-bottom: 8px;
  }

  /* ── Results Container ── */
  #results { display: none; }
  #results.show { display: block; animation: fadeIn 0.4s ease; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: translateY(0); } }

  /* ── Verdict Banner ── */
  .verdict {
    border-radius: 16px;
    padding: 22px 28px;
    margin-bottom: 24px;
    display: flex;
    align-items: flex-start;
    gap: 18px;
    backdrop-filter: blur(12px);
    box-shadow: 0 8px 24px rgba(0,0,0,0.3);
  }
  .verdict.beli {
    background: linear-gradient(135deg, rgba(46, 160, 67, 0.15), rgba(46, 160, 67, 0.05));
    border: 1px solid rgba(63, 185, 80, 0.4);
    box-shadow: 0 8px 24px var(--green-glow);
  }
  .verdict.tunggu {
    background: linear-gradient(135deg, rgba(210, 153, 34, 0.18), rgba(210, 153, 34, 0.05));
    border: 1px solid rgba(210, 153, 34, 0.4);
    box-shadow: 0 8px 24px var(--amber-glow);
  }
  .verdict.sebentar {
    background: linear-gradient(135deg, rgba(88, 166, 255, 0.15), rgba(88, 166, 255, 0.05));
    border: 1px solid rgba(88, 166, 255, 0.4);
    box-shadow: 0 8px 24px var(--accent-glow);
  }
  .verdict-icon { font-size: 38px; }
  .verdict-title {
    font-size: 1.18rem;
    font-weight: 700;
    margin-bottom: 6px;
    color: #fff;
  }
  .verdict-reason {
    font-size: 0.92rem;
    color: #c9d1d9;
    line-height: 1.5;
  }

  /* ── Info Cards ── */
  .info-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 16px;
    margin-bottom: 28px;
  }
  .icard {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    transition: transform 0.2s, border-color 0.2s;
  }
  .icard:hover { transform: translateY(-3px); border-color: var(--border-hover); }
  .icard-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--text-muted);
    margin-bottom: 8px;
  }
  .icard-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.45rem;
    font-weight: 700;
    color: #fff;
  }
  .icard-sub {
    font-size: 0.8rem;
    margin-top: 6px;
    color: var(--text-muted);
  }
  .icard.green .icard-value { color: var(--green); }
  .icard.amber .icard-value { color: var(--amber); }
  .icard.blue .icard-value  { color: var(--accent); }

  /* ── Section Title ── */
  .section-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
  }

  /* ── Charts ── */
  .charts-grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 20px;
    margin-bottom: 30px;
  }
  .chart-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px;
    overflow: hidden;
  }
  .chart-card h3 {
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 14px;
  }
  .chart-img-wrap {
    width: 100%;
    text-align: center;
  }
  .chart-img-wrap img {
    max-width: 100%;
    height: auto;
    border-radius: 10px;
  }

  /* ── Prediction Table ── */
  .table-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 30px;
    overflow-x: auto;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.9rem;
  }
  th {
    text-align: left;
    padding: 12px 14px;
    color: var(--text-muted);
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    border-bottom: 1px solid var(--border);
  }
  td {
    padding: 14px;
    border-bottom: 1px solid rgba(48, 54, 61, 0.4);
  }
  tr:last-child td { border-bottom: none; }
  tr:hover td { background: rgba(88, 166, 255, 0.05); }
  tr.best-row td {
    background: rgba(46, 160, 67, 0.12);
  }

  .badge-best {
    background: rgba(46, 160, 67, 0.2);
    color: var(--green);
    border: 1px solid rgba(63, 185, 80, 0.5);
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.75rem;
    font-weight: 700;
  }
  .badge-now {
    background: rgba(88, 166, 255, 0.15);
    color: var(--accent);
    border: 1px solid rgba(88, 166, 255, 0.4);
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.75rem;
    font-weight: 600;
  }
  .disc-badge {
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 0.8rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
  }
  .disc-badge.active {
    background: rgba(210, 153, 34, 0.2);
    color: var(--amber);
    border: 1px solid rgba(210, 153, 34, 0.4);
  }
  .disc-badge.none {
    color: var(--text-muted);
  }

  /* ── Loading Overlay ── */
  #loadingOverlay {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(9, 13, 22, 0.85);
    backdrop-filter: blur(8px);
    z-index: 999;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    gap: 16px;
  }
  #loadingOverlay.show { display: flex; }
  .spinner {
    width: 48px;
    height: 48px;
    border: 3px solid rgba(88, 166, 255, 0.2);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.75s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  #errorMsg {
    display: none;
    background: rgba(248, 81, 73, 0.15);
    border: 1px solid rgba(248, 81, 73, 0.4);
    color: #ff7b72;
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 20px;
    font-size: 0.92rem;
  }

  footer {
    text-align: center;
    padding: 24px;
    color: var(--text-muted);
    font-size: 0.8rem;
    border-top: 1px solid var(--border);
  }
</style>
</head>
<body>

<div id="loadingOverlay">
  <div class="spinner"></div>
  <div style="color: var(--text-primary); font-weight:600; font-size:1rem;">Menganalisis Tren Harga Steam...</div>
</div>

<header>
  <div class="logo-wrap">
    <div class="logo-icon">🎮</div>
    <div class="logo-title">
      <h1>Steam Price Predictor</h1>
      <span>Harga Steam Indonesia dan estimasi bulanan</span>
    </div>
  </div>
  <div class="header-badge">Indonesia · IDR</div>
</header>

<main>
  <div class="search-container">
    <div class="search-wrap">
      <div class="search-input-wrap">
        <span class="search-icon">🔎</span>
        <input id="searchInput" type="text"
               placeholder="Ketik judul game Steam... contoh: Manor Lords, Portal 2, Terraria"
               autocomplete="off" spellcheck="false">
        <div id="suggestions"></div>
      </div>
      <button class="btn-predict" onclick="runPredict()">PREDIKSI HARGA</button>
    </div>

    <div class="quick-tags">
      <span>Contoh Populer:</span>
      <div class="qtag" onclick="quickSearch('Manor Lords')">Manor Lords</div>
      <div class="qtag" onclick="quickSearch('Portal 2')">Portal 2</div>
      <div class="qtag" onclick="quickSearch('Left 4 Dead 2')">Left 4 Dead 2</div>
      <div class="qtag" onclick="quickSearch('Terraria')">Terraria</div>
      <div class="qtag" onclick="quickSearch('The Witcher 3: Wild Hunt')">The Witcher 3</div>
    </div>
  </div>

  <div id="errorMsg"></div>

  <div id="emptyState">
    <div class="icon">✨</div>
    <h2>Temukan Momen Terbaik Membeli Game Steam</h2>
    <p>Bandingkan harga Steam saat ini dengan estimasi harga pada tanggal 1 di 11 bulan berikutnya.</p>
  </div>

  <div id="results">
    <!-- Rekomendasi Beli -->
    <div id="verdictEl" class="verdict">
      <div class="verdict-icon" id="vIcon">⏳</div>
      <div>
        <div class="verdict-title" id="vTitle">—</div>
        <div class="verdict-reason" id="vReason">—</div>
      </div>
    </div>

    <!-- Info Cards -->
    <div class="info-grid">
      <div class="icard">
        <div class="icard-label">🏷️ Harga Normal (Base)</div>
        <div class="icard-value" id="iRegular">—</div>
        <div class="icard-sub">Harga resmi tanpa promo</div>
      </div>
      <div class="icard blue">
        <div class="icard-label" id="currentLabel">💰 Harga terakhir</div>
        <div class="icard-value" id="iCurrent">—</div>
        <div class="icard-sub" id="iCurrentDate">—</div>
      </div>
      <div class="icard green">
        <div class="icard-label">🏆 Prediksi Harga Terendah</div>
        <div class="icard-value" id="iBest">—</div>
        <div class="icard-sub" id="iBestMonth">—</div>
      </div>
      <div class="icard amber">
        <div class="icard-label">📉 Potensi Hemat</div>
        <div class="icard-value" id="iSave">—</div>
        <div class="icard-sub" id="iSaveSub">—</div>
      </div>
    </div>

    <!-- Visualisasi Grafik -->
    <div class="section-title">📊 Analisis Grafik Prediksi & Histori</div>
    <div class="charts-grid">
      <div class="chart-card">
        <h3>Harga saat ini dan proyeksi 11 awal bulan berikutnya</h3>
        <p>Estimasi diskon masih eksperimental. Harga di tengah bulan bisa berbeda.</p>
        <div class="chart-img-wrap" id="priceChartWrap"></div>
      </div>
      <div class="chart-card">
        <h3>Riwayat Pergerakan Harga Historis Game</h3>
        <div class="chart-img-wrap" id="histChartWrap"></div>
      </div>
    </div>

    <!-- Tabel Prediksi -->
    <div id="forecastHeading" class="section-title">📅 Harga terakhir dan estimasi setiap tanggal 1</div>
    <div id="forecastTable" class="table-card">
      <table>
        <thead>
          <tr>
            <th>Bulan</th>
            <th>Harga Steam</th>
            <th>Estimasi Diskon</th>
            <th>Peluang Diskon</th>
            <th>Rekomendasi</th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
    </div>

    <!-- Validasi Model -->
    <div id="valSection" style="display:none;">
      <div class="section-title">🎯 Validasi Akurasi Historis Model</div>
      <div class="table-card">
        <div style="margin-bottom:12px; font-size:0.85rem; color:var(--text-muted);">
          <strong id="valTitle" style="color:var(--green)"></strong> — <span id="valDesc"></span>
        </div>
        <table>
          <thead>
            <tr>
              <th>Bulan Historis</th>
              <th>Harga Riil Steam</th>
              <th>Prediksi Model AI</th>
              <th>Selisih Error</th>
            </tr>
          </thead>
          <tbody id="validationBody"></tbody>
        </table>
      </div>
    </div>

  </div>
</main>

<footer>
  Steam Price Predictor · Harga terkini diambil dari Steam saat prediksi diminta · Riwayat harga dari ITAD
</footer>

<script>
let selectedGame = null, debounceTimer = null, activeIndex = -1;
const searchInput = document.getElementById('searchInput');
const suggestBox  = document.getElementById('suggestions');

function quickSearch(name) {
  searchInput.value = name;
  selectedGame = name;
  runPredict();
}

function openSug()  { suggestBox.classList.add('open'); }
function closeSug() { suggestBox.classList.remove('open'); activeIndex = -1; }

function selectGame(name) {
  selectedGame = name;
  searchInput.value = name;
  closeSug();
  runPredict();
}

function renderSug(games) {
  if (!games.length) { closeSug(); return; }
  suggestBox.replaceChildren();
  games.slice(0, 25).forEach(g => {
    const option = document.createElement('div');
    option.className = 'sg';
    option.textContent = `🎮 ${g}`;
    option.addEventListener('click', () => selectGame(g));
    suggestBox.appendChild(option);
  });
  openSug();
}

async function fetchSug(q) {
  try {
    const r = await fetch(`/api/games?q=${encodeURIComponent(q)}`);
    const d = await r.json();
    renderSug(d.games || []);
  } catch { closeSug(); }
}

searchInput.addEventListener('input', () => {
  selectedGame = null;
  clearTimeout(debounceTimer);
  const q = searchInput.value.trim();
  if (q.length < 2) { closeSug(); return; }
  debounceTimer = setTimeout(() => fetchSug(q), 180);
});

searchInput.addEventListener('keydown', e => {
  if (e.key === 'Enter') {
    closeSug();
    runPredict();
  } else if (e.key === 'Escape') {
    closeSug();
  }
});

document.addEventListener('mousedown', e => {
  if (!e.target.closest('.search-input-wrap')) closeSug();
});

async function runPredict() {
  const game = selectedGame || searchInput.value.trim();
  if (!game) return;
  closeSug();
  document.getElementById('results').classList.remove('show');
  document.getElementById('loadingOverlay').classList.add('show');
  document.getElementById('errorMsg').style.display = 'none';

  try {
    const response = await fetch(`/api/results?game=${encodeURIComponent(game)}`);
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || 'Gagal mengambil prediksi.');
    renderResults(payload.prediction, payload.charts, payload.validation);
  } catch (err) {
    const el = document.getElementById('errorMsg');
    el.textContent = 'Terjadi kendala: ' + (err.message || 'Game tidak ditemukan.');
    el.style.display = 'block';
  } finally {
    document.getElementById('loadingOverlay').classList.remove('show');
  }
}

function renderResults(pred, charts, val) {
  const {
    months, pred_prices, pred_disc_pcts, disc_prob, best_idx,
    regular_price, current_price, current_disc, current_date,
    savings_pct, months_to_wait, verdict, verdict_label, verdict_reason
  } = pred;

  // Verdict Banner
  const banner = document.getElementById('verdictEl');
  banner.className = `verdict ${verdict.toLowerCase().includes('beli') ? 'beli' : verdict.toLowerCase().includes('tunggu') ? 'tunggu' : 'sebentar'}`;
  document.getElementById('vIcon').textContent = verdict.includes('BELI') ? '🛒' : '⏳';
  document.getElementById('vTitle').textContent = verdict_label;
  document.getElementById('vReason').textContent = pred.live_price_warning
    ? `${verdict_reason} ${pred.live_price_warning}` : verdict_reason;

  // Info Cards
  document.getElementById('iRegular').textContent = `Rp${fmt(regular_price)}`;
  document.getElementById('iCurrent').textContent = current_price ? `Rp${fmt(current_price)}` : '—';
  document.getElementById('currentLabel').textContent = pred.live_price_available
    ? '💰 Harga Steam Saat Ini' : '💰 Harga Historis Terakhir';
  if (pred.live_price_available) {
    const fetched = new Date(pred.price_fetched_at).toLocaleString('id-ID', {
      timeZone: 'Asia/Jakarta', dateStyle: 'medium', timeStyle: 'short'
    });
    document.getElementById('iCurrentDate').textContent =
      `Steam live · diambil ${fetched} WIB${current_disc > 0 ? ` · diskon ${current_disc.toFixed(0)}%` : ''}`;
  } else {
    document.getElementById('iCurrentDate').textContent =
      `Data historis per ${current_date} · harga live Steam tidak tersedia`;
  }
  const available = months.length > 0;
  document.querySelectorAll('.icard.green, .icard.amber, .charts-grid .chart-card:first-child, #forecastTable, #forecastHeading')
    .forEach(el => el.style.display = available ? '' : 'none');
  if (available) {
    document.getElementById('iBest').textContent = `Rp${fmt(pred_prices[best_idx])}`;
    document.getElementById('iBestMonth').textContent = months_to_wait === 0 ? `${months[best_idx]} (Bulan Ini)` : `${months[best_idx]} · ~${months_to_wait} bulan lagi`;
    document.getElementById('iSave').textContent = savings_pct > 1 ? `${savings_pct.toFixed(0)}% Lebih Murah` : 'Stabil / Mirip';
    document.getElementById('iSaveSub').textContent = savings_pct > 1 ? `Potensi hemat Rp${fmt(current_price - pred_prices[best_idx])}` : 'Tidak ada selisih diskon besar';

    // Charts
    document.getElementById('priceChartWrap').innerHTML = `<img src="data:image/png;base64,${charts.price_chart}" alt="Grafik Prediksi Harga">`;
  }
  document.getElementById('histChartWrap').innerHTML  = `<img src="data:image/png;base64,${charts.history_chart}" alt="Grafik Riwayat Harga">`;

  // Table
  document.getElementById('tableBody').innerHTML = months.map((mo, i) => {
    const isBest = (i === best_idx);
    const dp = disc_prob[i];
    const discPct = pred_disc_pcts[i];

    const discBadge = discPct > 0 
      ? `<span class="disc-badge active">-${discPct}%</span>` 
      : `<span class="disc-badge none">0%</span>`;

    let status = '';
    if (isBest) status = '<span class="badge-best">🏆 Harga Terendah</span>';
    if (i === 0) status += ' <span class="badge-now">📌 Bulan Ini</span>';

    return `<tr class="${isBest ? 'best-row' : ''}">
      <td><b>${mo}</b></td>
      <td style="font-family:'JetBrains Mono',monospace; font-weight:700; color:${isBest ? 'var(--green)' : 'var(--text-primary)'}">Rp${fmt(pred_prices[i])}</td>
      <td>${discBadge}</td>
      <td><span style="color:${dp >= 0.5 ? 'var(--amber)' : 'var(--text-muted)'}; font-weight:600;">${i === 0 ? 'Teramati' : (dp * 100).toFixed(0) + '%'}</span></td>
      <td>${status}</td>
    </tr>`;
  }).filter(Boolean).join('');

  // Validation
  const valSec = document.getElementById('valSection');
  if (val && val.accuracy_available) {
    document.getElementById('valTitle').textContent = `Tingkat Akurasi Model: ${(100 - val.avg_error_pct).toFixed(1)}%`;
    document.getElementById('valDesc').textContent = `Rata-rata deviasi error historis: ${val.avg_error_pct}%`;
    document.getElementById('validationBody').innerHTML = val.validation_data.map(v => `
      <tr>
        <td><b>${v.month_name}</b></td>
        <td style="font-family:'JetBrains Mono',monospace;">Rp${fmt(v.actual_price)}</td>
        <td style="font-family:'JetBrains Mono',monospace; color:var(--green);">Rp${fmt(v.pred_price)}</td>
        <td style="color:${v.error_pct > 15 ? 'var(--amber)' : 'var(--green)'}; font-weight:600;">${v.error_pct.toFixed(1)}%</td>
      </tr>
    `).join('');
    valSec.style.display = 'block';
  } else {
    valSec.style.display = 'none';
  }

  document.getElementById('emptyState').style.display = 'none';
  const r = document.getElementById('results');
  r.classList.add('show');
  r.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function fmt(v) { return Math.round(v).toLocaleString('id-ID'); }
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=True)
