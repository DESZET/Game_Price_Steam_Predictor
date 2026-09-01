"""
Steam Game Price Predictor — Enterprise-Grade Mass Scraper & Feature Pipeline
scrappingdata.py — Mass Scraping of Steam Catalog & Rich Historical Pricing Engine

Fitur & Peningkatan:
    1. Multi-Source Discovery: Menjaring ribuan game Steam populer & berbayar via SteamSpy API + Steam Store multi-kategori/genre search.
    2. Concurrent Multi-Threaded Engine: ThreadPoolExecutor dengan auto-retry & rate limiter adaptif.
    3. Checkpoint & Resume: Menyimpan progress ke JSON dan buffer CSV secara berkala sehingga proses resumable dan aman dari interupsi.
    4. Ekstraksi Metadata Lengkap: Release date, Metacritic score, User Recommendations, Genres, Publishers, Developers, Is Free.
    5. Domain Feature Engineering Akurat:
       - Valve Steam 30-Day Discount Cooldown (days_since_last_discount, is_cooldown_active)
       - Steam Major Sales Event Seasonality (Summer, Winter, Autumn, Spring, Halloween)
       - Rekor & Profil Diskon Historis per Game (hist_max_discount, hist_median_discount, hist_min_discount, discount_frequency)
       - Usia & Kategori Game (game_age_years, genre indicators, log_recommendations)
       - Time-Series Rolling Statistics & Lag Features (rolling_mean_30, rolling_min_30, lag_price_7, lag_discount_7)
    6. Sinkronisasi Otomatis: Menyimpan ke dataset_steam/ dan proyek_mining/ agar langsung siap ditrain oleh 01_train.py.

Cara Pakai:
    python scrappingdata.py                        # scrape default 1000 game
    python scrappingdata.py --max-games 3000       # scrape 3000 game
    python scrappingdata.py --resume               # lanjutkan dari checkpoint terakhir
    python scrappingdata.py --workers 10           # gunakan 10 worker threads
    python scrappingdata.py --update-only          # update harga hari ini
    python scrappingdata.py --no-mlflow            # skip MLflow tracking
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Dict, List, Optional, Tuple

# Set encoding terminal agar aman di Windows
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import mlflow
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════════════════
# KONFIGURASI UMUM
# ══════════════════════════════════════════════════════════════════════════════
ITAD_API_KEY = os.getenv("ITAD_API_KEY", "93669385c47901baecd5d4349707c6f7f34e7d5f")
BASE_URL     = "https://api.isthereanydeal.com"
COUNTRY      = "ID"
DEFAULT_DELAY = 0.4
DEFAULT_WORKERS = 8
DEFAULT_MAX_GAMES = 1000
DEFAULT_SINCE_DAYS = 1800  # ~5 tahun histori

OUTPUT_DIR     = "dataset_steam"
HISTORY_CSV    = os.path.join(OUTPUT_DIR, "price_history.csv")
META_CSV       = os.path.join(OUTPUT_DIR, "game_metadata.csv")
ML_READY_CSV   = os.path.join(OUTPUT_DIR, "ml_ready_dataset.csv")
CHECKPOINT_FILE= os.path.join(OUTPUT_DIR, "scraping_checkpoint.json")

# Target copy untuk integrasi sub-folder
SYNC_TARGETS = [
    os.path.join("proyek_mining", "ml_ready_dataset.csv"),
    os.path.join("proyek_mining", "ml_ready_steam_clean.csv"),
    os.path.join("proyek_mining", "GAME_PREDICTION", "ml_ready_steam_clean.csv"),
]

# DagsHub MLflow Config
DAGSHUB_USERNAME    = os.getenv("MLFLOW_TRACKING_USERNAME", "DESZET")
DAGSHUB_REPO        = os.getenv("DAGSHUB_REPO",             "proyek_mining")
DAGSHUB_TOKEN       = os.getenv("MLFLOW_TRACKING_PASSWORD",  "61675db7df207b7cc5d8cccf51defe0bf918f9df")
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"https://dagshub.com/{DAGSHUB_USERNAME}/{DAGSHUB_REPO}.mlflow"
)
EXPERIMENT_NAME = "steam-data-scraping"

OUTPUT_DIR = "dataset_steam"
os.makedirs(OUTPUT_DIR, exist_ok=True)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
HEADERS = {"User-Agent": USER_AGENT}


# ══════════════════════════════════════════════════════════════════════════════
# 1. STEAM SALE CALENDAR WEIGHTS
# ══════════════════════════════════════════════════════════════════════════════
def get_major_sale_weight(month: int) -> Tuple[int, float]:
    """
    Mengembalikan (is_major_sale, sale_weight) sesuai kalender resmi Valve Steam:
      - Summer Sale: Juni (6) & Juli (7) -> weight 2.0
      - Winter / Holiday Sale: Desember (12) & Januari (1) -> weight 2.0
      - Autumn / Black Friday Sale: November (11) -> weight 1.5
      - Spring Sale: Maret (3) -> weight 1.2
      - Halloween / Scream Fest: Oktober (10) -> weight 1.0
      - Bulan Reguler: weight 0.2
    """
    if month in [6, 7, 12, 1]:
        return 1, 2.0
    elif month == 11:
        return 1, 1.5
    elif month == 3:
        return 1, 1.2
    elif month == 10:
        return 1, 1.0
    else:
        return 0, 0.2


# ══════════════════════════════════════════════════════════════════════════════
# 2. DISCOVERY ENGINE: MULTI-SOURCE STEAM CATALOG COLLECTOR
# ══════════════════════════════════════════════════════════════════════════════
def fetch_steamspy_games(max_pages: int = 15) -> Dict[int, str]:
    """
    Mengambil ribuan game terpopuler dan terlaris dari SteamSpy API.
    Setiap halaman mengembalikan 1.000 game teratas berdasarkan jumlah pemain / pemilik.
    """
    games = {}
    print(f"  [Discovery] Mengambil katalog dari SteamSpy (hingga {max_pages} halaman)...")
    for page in range(max_pages):
        url = f"https://steamspy.com/api.php?request=all&page={page}"
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            if r.status_code == 200:
                data = r.json()
                if not data or not isinstance(data, dict):
                    break
                for aid_str, g in data.items():
                    try:
                        aid = int(aid_str)
                        name = g.get("name", "").strip()
                        if aid and name and aid not in games:
                            games[aid] = name
                    except (ValueError, TypeError):
                        continue
            else:
                break
        except Exception as e:
            print(f"  [WARN] SteamSpy page {page}: {e}")
            break
        time.sleep(0.3)
    print(f"  [OK] SteamSpy: {len(games)} game ditemukan.")
    return games


def fetch_steam_store_search(num_games: int = 1500) -> Dict[int, str]:
    """
    Mengambil game dari Steam Store Search API dengan berbagai filter
    (Popular, Top Sellers, Top Rated, dan per-Genre), menyaring category1=998 (Hanya Game, tanpa DLC).
    """
    games = {}
    games_per_page = 100
    queries = [
        # Filter popular
        ("https://store.steampowered.com/search/results/?query&start={}&count=100&dynamic_data=&sort_by=_ASC&snr=1_7_7_230_7&filter=popular&category1=998&json=1", 10),
        # Filter topsellers
        ("https://store.steampowered.com/search/results/?query&start={}&count=100&dynamic_data=&sort_by=_ASC&snr=1_7_7_230_7&filter=topsellers&category1=998&json=1", 10),
        # Sort by user reviews
        ("https://store.steampowered.com/search/results/?query&start={}&count=100&dynamic_data=&sort_by=Reviews_DESC&snr=1_7_7_230_7&category1=998&json=1", 10),
        # Major Genres: Action, RPG, Strategy, Indie, Adventure, Simulation
        ("https://store.steampowered.com/search/results/?query&start={}&count=100&tags=19&category1=998&json=1", 5),   # Action
        ("https://store.steampowered.com/search/results/?query&start={}&count=100&tags=122&category1=998&json=1", 5),  # RPG
        ("https://store.steampowered.com/search/results/?query&start={}&count=100&tags=9&category1=998&json=1", 5),    # Strategy
        ("https://store.steampowered.com/search/results/?query&start={}&count=100&tags=492&category1=998&json=1", 5),  # Indie
        ("https://store.steampowered.com/search/results/?query&start={}&count=100&tags=21&category1=998&json=1", 5),   # Adventure
        ("https://store.steampowered.com/search/results/?query&start={}&count=100&tags=599&category1=998&json=1", 5),  # Simulation
    ]

    print("  [Discovery] Mengambil katalog dari Steam Store API (multi-kategori & genre)...")
    for url_tmpl, max_p in queries:
        for page in range(max_p):
            start = page * games_per_page
            url = url_tmpl.format(start)
            try:
                r = requests.get(url, headers=HEADERS, timeout=15)
                if r.status_code == 200:
                    data = r.json()
                    items = data.get("items", [])
                    if not items:
                        break
                    for item in items:
                        app_id = item.get("id")
                        name = item.get("name", "").strip()
                        if not app_id:
                            logo_url = item.get("logo", "")
                            try:
                                app_id = int(logo_url.split("/apps/")[1].split("/")[0])
                            except Exception:
                                app_id = None
                        if app_id and name and int(app_id) not in games:
                            games[int(app_id)] = name
                else:
                    break
            except Exception:
                pass
            time.sleep(0.25)

    print(f"  [OK] Steam Store Search: {len(games)} game ditemukan.")
    return games


def get_all_steam_catalog(target_count: int = DEFAULT_MAX_GAMES) -> Dict[int, str]:
    """
    Menggabungkan seluruh sumber penemuan game Steam (SteamSpy + Steam Store API).
    Prioritas urutan: Game terpopuler & paling banyak dimainkan terlebih dahulu.
    """
    print(f"\n[1/4] Mengumpulkan katalog game Steam (Target: {target_count if target_count > 0 else 'SEMUA'} game)...")
    
    # 1. Ambil dari SteamSpy
    num_spy_pages = max(5, math.ceil(target_count / 1000) + 3) if target_count > 0 else 30
    spy_games = fetch_steamspy_games(max_pages=num_spy_pages)
    
    # 2. Ambil dari Steam Store
    store_games = fetch_steam_store_search(num_games=target_count)
    
    # 3. Gabungkan dan deduplikasi (urutan SteamSpy lalu Steam Store)
    combined: Dict[int, str] = {}
    for aid, name in spy_games.items():
        combined[aid] = name
        if target_count > 0 and len(combined) >= target_count:
            break

    if target_count == 0 or len(combined) < target_count:
        for aid, name in store_games.items():
            if aid not in combined:
                combined[aid] = name
            if target_count > 0 and len(combined) >= target_count:
                break

    print(f"  [OK] Total {len(combined)} game Steam unik berhasil dijaring.")
    return combined

GAME_LIST = get_popular_steam_games(MAX_GAMES_TO_SCRAPE)

# ══════════════════════════════════════════════════════════════════════════════
# 3. ITAD & STEAM STORE API CONCURRENT FETCHER
# ══════════════════════════════════════════════════════════════════════════════
def lookup_uuid(app_id: int, session: requests.Session, retries: int = 3) -> Optional[str]:
    """Konversi Steam App ID ke ITAD Game UUID dengan auto-retry."""
    for attempt in range(retries):
        try:
            r = session.get(
                f"{BASE_URL}/games/lookup/v1",
                params={"key": ITAD_API_KEY, "appid": app_id},
                timeout=12
            )
            if r.status_code == 200:
                data = r.json()
                if data.get("found"):
                    return data["game"]["id"]
                return None
            elif r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
            else:
                time.sleep(0.3)
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def get_price_history(uuid: str, app_id: int, name: str,
                      session: requests.Session, since_days: int = DEFAULT_SINCE_DAYS) -> List[Dict]:
    """Ambil riwayat transaksi harga & diskon resmi Steam IDR dari ITAD API."""
    since = (datetime.now(timezone.utc) - timedelta(days=since_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    for attempt in range(3):
        try:
            r = session.get(
                f"{BASE_URL}/games/history/v2",
                params={"key": ITAD_API_KEY, "id": uuid, "country": COUNTRY, "shops": 61, "since": since},
                timeout=15
            )
            if r.status_code == 200:
                rows = []
                for d in r.json():
                    deal = d.get("deal", {})
                    shop = d.get("shop", {})
                    price_val = deal.get("price", {}).get("amount")
                    reg_val   = deal.get("regular", {}).get("amount")
                    curr      = deal.get("price", {}).get("currency", "IDR")
                    if price_val is not None:
                        p_float = float(price_val)
                        reg_float = float(reg_val) if reg_val is not None else p_float
                        if curr == "USD" or p_float < 500:
                            p_float *= 16000.0
                            reg_float *= 16000.0
                        rows.append({
                            "app_id":       app_id,
                            "game_name":    name,
                            "date":         d.get("timestamp", "")[:10],
                            "price_idr":    p_float,
                            "regular_idr":  reg_float,
                            "discount_pct": float(deal.get("cut", 0)),
                            "shop":         shop.get("name", "Steam"),
                        })
                return rows
            elif r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
            else:
                time.sleep(0.3)
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return []


def get_steam_metadata(app_id: int, session: requests.Session) -> Dict:
    """Ambil metadata game lengkap (Release Date, Genres, Metacritic, Recommendations) dari Steam Store API."""
    for attempt in range(3):
        try:
            r = session.get(
                "https://store.steampowered.com/api/appdetails",
                params={"appids": app_id, "cc": "id", "l": "indonesian"},
                headers=HEADERS,
                timeout=12
            )
            if r.status_code == 200:
                data = r.json().get(str(app_id), {})
                if not data.get("success"):
                    return {}
                d = data.get("data", {})

                # Parse release date
                raw_rel = d.get("release_date", {}).get("date", "")
                parsed_rel = None
                if raw_rel:
                    try:
                        parsed_rel = pd.to_datetime(raw_rel, errors="coerce")
                        parsed_rel = str(parsed_rel.date()) if pd.notnull(parsed_rel) else None
                    except Exception:
                        parsed_rel = None

                genres = [g["description"] for g in d.get("genres", []) if "description" in g]
                publishers = d.get("publishers", [])
                developers = d.get("developers", [])
                metacritic = d.get("metacritic", {}).get("score", np.nan)
                recommendations = d.get("recommendations", {}).get("total", 0)

                return {
                    "app_id":          app_id,
                    "name":            d.get("name"),
                    "release_date":    parsed_rel or raw_rel,
                    "genres":          ", ".join(genres),
                    "metacritic":      metacritic,
                    "recommendations": recommendations,
                    "publishers":      ", ".join(publishers),
                    "developers":      ", ".join(developers),
                    "is_free":         1 if d.get("is_free", False) else 0,
                }
            elif r.status_code == 429:
                time.sleep(2.0 * (attempt + 1))
            else:
                time.sleep(0.3)
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return {}

all_history = []
meta_data = []

# ══════════════════════════════════════════════════════════════════════════════
# 4. ADVANCED FEATURE ENGINEERING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
def apply_features(df_hist: pd.DataFrame, df_meta: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Membangun fitur-fitur prediktif akurat berbasis domain Steam:
      1. Waktu: month, year, dayofweek, quarter
      2. Major Sales Kalender Steam: is_major_sale, major_sale_weight
      3. Valve 30-Day Discount Cooldown: days_since_last_discount, is_cooldown_active
      4. Normal Price Reconstruction: price_normal
      5. Historical Discount Stats: hist_max_discount, hist_min_discount, hist_median_discount, discount_frequency
      6. Rolling Statistics & Lags: rolling_mean_30, rolling_min_30, lag_price_7, lag_discount_7
      7. Metadata Enrichment: game_age_years, metacritic, recommendations, log_recommendations, genre indicators
    """
    print("\n  [Feature Engineering] Memproses dan mengkalkulasi fitur domain Steam...")
    df = df_hist.copy()
    
    # Standardisasi tipe data & filter anomali
    df["app_id"] = pd.to_numeric(df["app_id"], errors="coerce")
    df = df.dropna(subset=["app_id"])
    df["app_id"] = df["app_id"].astype(int)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["app_id", "date"]).reset_index(drop=True)

    # 1. Fitur Temporal Kalender
    df["month"]     = df["date"].dt.month
    df["year"]      = df["date"].dt.year
    df["dayofweek"] = df["date"].dt.dayofweek
    df["quarter"]   = df["date"].dt.quarter

    # 2. Kalender Event Major Sales Steam
    sales_info = df["month"].apply(get_major_sale_weight)
    df["is_major_sale"]     = [s[0] for s in sales_info]
    df["major_sale_weight"] = [s[1] for s in sales_info]

    # 3. Rekonstruksi Harga Normal (Regular Price IDR)
    if "regular_idr" in df.columns:
        df["price_normal"] = np.where(
            df["regular_idr"] > 0,
            df["regular_idr"],
            df.apply(
                lambda r: r["price_idr"] / (1.0 - r["discount_pct"] / 100.0)
                if 0 < r["discount_pct"] < 100 else r["price_idr"],
                axis=1
            )
        )
    else:
        df["price_normal"] = df.apply(
            lambda r: r["price_idr"] / (1.0 - r["discount_pct"] / 100.0)
            if 0 < r["discount_pct"] < 100 else r["price_idr"],
            axis=1
        )
    df["price_normal"] = df["price_normal"].clip(lower=1000.0, upper=10_000_000.0)

    # 4. Valve Steam 30-Day Discount Cooldown Rule
    df["last_disc_date"] = df["date"].where(df["discount_pct"] > 0)
    df["last_disc_date"] = df.groupby("app_id")["last_disc_date"].ffill()
    df["prev_disc_date"] = df.groupby("app_id")["last_disc_date"].shift(1)
    df["days_since_last_discount"] = (df["date"] - df["prev_disc_date"]).dt.days.fillna(365.0)
    df["days_since_last_discount"] = df["days_since_last_discount"].clip(lower=0.0, upper=1000.0)
    df["is_cooldown_active"] = np.where(
        (df["days_since_last_discount"] < 30.0) & (df["is_major_sale"] == 0),
        1, 0
    )
    df.drop(columns=["last_disc_date", "prev_disc_date"], inplace=True, errors="ignore")

    # 5. Statistik Diskon Historis per Game
    grp_all = df.groupby("app_id")
    df["hist_max_discount"] = grp_all["discount_pct"].transform("max")
    df["has_discount"]      = (df["discount_pct"] > 0).astype(int)
    df["discount_frequency"] = grp_all["has_discount"].transform("mean")

    disc_pos = df[df["discount_pct"] > 0].groupby("app_id")["discount_pct"].median()
    df["hist_median_discount"] = df["app_id"].map(disc_pos).fillna(df["hist_max_discount"] * 0.75).fillna(0.0)
    
    disc_min = df[df["discount_pct"] > 0].groupby("app_id")["discount_pct"].min()
    df["hist_min_discount"] = df["app_id"].map(disc_min).fillna(0.0)

    # 6. Rolling & Lag Statistics
    grp_norm = df.groupby("app_id")["price_normal"]
    df["rolling_mean_30"] = grp_norm.transform(lambda x: x.shift(1).rolling(30, min_periods=1).mean())
    df["rolling_min_30"]  = grp_norm.transform(lambda x: x.shift(1).rolling(30, min_periods=1).min())
    df["lag_price_7"]     = grp_norm.transform(lambda x: x.shift(7))
    df["lag_discount_7"]  = df.groupby("app_id")["discount_pct"].transform(lambda x: x.shift(7))
    df["lag_discount_30"] = df.groupby("app_id")["discount_pct"].transform(lambda x: x.shift(30))

    # Fill NA untuk lag/rolling
    for col in ["rolling_mean_30", "rolling_min_30", "lag_price_7", "lag_discount_7", "lag_discount_30"]:
        df[col] = df.groupby("app_id")[col].transform(lambda x: x.ffill().bfill())
        df[col] = df[col].fillna(0.0)

    # 7. Metadata Enrichment & Usia Game
    if df_meta is not None and not df_meta.empty:
        df_m = df_meta.copy()
        df_m["app_id"] = pd.to_numeric(df_m["app_id"], errors="coerce")
        df_m = df_m.dropna(subset=["app_id"])
        df_m["app_id"] = df_m["app_id"].astype(int)
        df_m = df_m.drop_duplicates(subset=["app_id"])

        meta_cols = [c for c in ["app_id", "release_date", "genres", "metacritic", "recommendations", "publishers", "is_free"] if c in df_m.columns]
        df = pd.merge(df, df_m[meta_cols], on="app_id", how="left")

        # Usia Game (Tahun)
        if "release_date" in df.columns:
            rel_dt = pd.to_datetime(df["release_date"], errors="coerce")
            df["game_age_years"] = np.clip((df["date"] - rel_dt).dt.days / 365.25, 0.0, 30.0)
            df["game_age_years"] = df["game_age_years"].fillna(3.0)
        else:
            df["game_age_years"] = 3.0

        # Metacritic & Recommendations
        if "metacritic" in df.columns:
            df["metacritic"] = pd.to_numeric(df["metacritic"], errors="coerce").fillna(75.0)
        else:
            df["metacritic"] = 75.0

        if "recommendations" in df.columns:
            df["recommendations"] = pd.to_numeric(df["recommendations"], errors="coerce").fillna(0.0)
            df["log_recommendations"] = np.log1p(df["recommendations"])
        else:
            df["recommendations"] = 0.0
            df["log_recommendations"] = 0.0

        # Genre indicator flags
        if "genres" in df.columns:
            genres_str = df["genres"].fillna("").astype(str).str.lower()
            df["is_indie"]      = genres_str.str.contains("indie").astype(int)
            df["is_action"]     = genres_str.str.contains("action").astype(int)
            df["is_rpg"]        = genres_str.str.contains("rpg").astype(int)
            df["is_strategy"]   = genres_str.str.contains("strategy").astype(int)
            df["is_adventure"]  = genres_str.str.contains("adventure").astype(int)
            df["is_simulation"] = genres_str.str.contains("simulation").astype(int)
    else:
        df["game_age_years"] = 3.0
        df["metacritic"] = 75.0
        df["recommendations"] = 0.0
        df["log_recommendations"] = 0.0
        df["is_indie"] = 0
        df["is_action"] = 0
        df["is_rpg"] = 0
        df["is_strategy"] = 0
        df["is_adventure"] = 0
        df["is_simulation"] = 0

    print(f"  [OK] Feature Engineering selesai: {df.shape[0]} baris, {df.shape[1]} kolom.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 5. RESUMABLE CONCURRENT SCRAPER ENGINE
# ══════════════════════════════════════════════════════════════════════════════
class CheckpointManager:
    def __init__(self, path: str = CHECKPOINT_FILE):
        self.path = path
        self.lock = Lock()
        self.completed_app_ids = set()
        self.failed_app_ids = set()
        self.load()

    def load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.completed_app_ids = set(data.get("completed", []))
                    self.failed_app_ids = set(data.get("failed", []))
            except Exception:
                pass

    def save(self):
        with self.lock:
            try:
                with open(self.path, "w", encoding="utf-8") as f:
                    json.dump({
                        "completed": list(self.completed_app_ids),
                        "failed": list(self.failed_app_ids),
                        "last_updated": datetime.utcnow().isoformat(),
                    }, f, indent=2)
            except Exception:
                pass

    def mark_completed(self, app_id: int):
        with self.lock:
            self.completed_app_ids.add(app_id)
            if app_id in self.failed_app_ids:
                self.failed_app_ids.remove(app_id)

    def mark_failed(self, app_id: int):
        with self.lock:
            self.failed_app_ids.add(app_id)


def scrape_single_game(app_id: int, name: str, since_days: int) -> Tuple[int, List[Dict], Optional[Dict]]:
    """Worker function untuk mengambil histori harga dan metadata game."""
    session = requests.Session()
    session.headers.update(HEADERS)

    # 1. Lookup UUID ITAD
    uuid = lookup_uuid(app_id, session)
    hist_rows = []
    if uuid:
        hist_rows = get_price_history(uuid, app_id, name, session, since_days=since_days)

    # 2. Ambil Metadata Steam Store
    meta_dict = get_steam_metadata(app_id, session)
    if not meta_dict and name:
        meta_dict = {
            "app_id": app_id,
            "name": name,
            "release_date": None,
            "genres": "",
            "metacritic": np.nan,
            "recommendations": 0,
            "publishers": "",
            "developers": "",
            "is_free": 0,
        }

    return app_id, hist_rows, meta_dict


def run_mass_scrape(max_games: int, workers: int, since_days: int, resume: bool, use_mlflow: bool):
    """Menjalankan scraping massal katalog game Steam secara paralel dan tahan interupsi."""
    start_time = datetime.now()
    checkpoint = CheckpointManager()

    # 1. Kumpulkan daftar katalog game
    catalog = get_all_steam_catalog(max_games)
    all_app_ids = list(catalog.keys())

    # Filter yang sudah selesai jika resume
    if resume and checkpoint.completed_app_ids:
        app_ids_to_scrape = [aid for aid in all_app_ids if aid not in checkpoint.completed_app_ids]
        print(f"  [Resume] {len(checkpoint.completed_app_ids)} game sudah ada di checkpoint. "
              f"Melanjutkan {len(app_ids_to_scrape)} game tersisa.")
    else:
        app_ids_to_scrape = all_app_ids
        if not resume and os.path.exists(CHECKPOINT_FILE):
            try:
                os.remove(CHECKPOINT_FILE)
            except Exception:
                pass
            checkpoint = CheckpointManager()

    # Load data yang sudah ada jika resume
    all_history = []
    all_meta = []
    if resume and os.path.exists(HISTORY_CSV) and os.path.exists(META_CSV):
        try:
            df_h_exist = pd.read_csv(HISTORY_CSV)
            all_history = df_h_exist.to_dict("records")
            df_m_exist = pd.read_csv(META_CSV)
            all_meta = df_m_exist.to_dict("records")
            print(f"  [Resume] Memuat {len(all_history)} baris histori dan {len(all_meta)} metadata sebelumnya.")
        except Exception:
            pass

    print(f"\n[2/4] Memulai Concurrent Scraping ({len(app_ids_to_scrape)} game, {workers} workers, ~{since_days} hari histori)...")

    success_count = 0
    fail_count = 0
    buffer_counter = 0

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(scrape_single_game, aid, catalog[aid], since_days): aid
            for aid in app_ids_to_scrape
        }

        with tqdm(total=len(futures), desc="  Scraping Games", unit="game") as pbar:
            for future in as_completed(futures):
                aid = futures[future]
                try:
                    app_id, hist_rows, meta_dict = future.result()
                    if hist_rows:
                        all_history.extend(hist_rows)
                        success_count += 1
                        checkpoint.mark_completed(app_id)
                    else:
                        fail_count += 1
                        checkpoint.mark_failed(app_id)

                    if meta_dict:
                        all_meta.append(meta_dict)

                except Exception as e:
                    fail_count += 1
                    checkpoint.mark_failed(aid)

                pbar.update(1)
                buffer_counter += 1

                # Simpan buffer berkala setiap 50 game
                if buffer_counter >= 50:
                    buffer_counter = 0
                    checkpoint.save()
                    if all_history:
                        pd.DataFrame(all_history).to_csv(HISTORY_CSV, index=False)
                    if all_meta:
                        pd.DataFrame(all_meta).to_csv(META_CSV, index=False)

    # Simpan checkpoint final
    checkpoint.save()

    # 3. Proses Akhir & Feature Engineering
    print(f"\n[3/4] Menggabungkan dataset & feature engineering...")
    if not all_history:
        print("  [ERROR] Tidak ada data histori yang berhasil diambil.")
        return None, None, None

    df_hist = pd.DataFrame(all_history).drop_duplicates(subset=["app_id", "date", "shop"])
    df_meta = pd.DataFrame(all_meta).drop_duplicates(subset=["app_id"]) if all_meta else pd.DataFrame()

    # Simpan raw files
    df_hist.to_csv(HISTORY_CSV, index=False)
    if not df_meta.empty:
        df_meta.to_csv(META_CSV, index=False)
    print(f"  [OK] Raw Histori : {HISTORY_CSV} ({len(df_hist)} baris)")
    print(f"  [OK] Raw Metadata: {META_CSV} ({len(df_meta)} game)")

    # Terapkan feature engineering lengkap
    df_ml = apply_features(df_hist, df_meta)
    df_ml.to_csv(ML_READY_CSV, index=False)
    print(f"  [OK] ML Ready CSV: {ML_READY_CSV} ({len(df_ml)} baris)")

    # Sinkronisasi ke subdirektori proyek_mining
    for target in SYNC_TARGETS:
        try:
            target_dir = os.path.dirname(target)
            if os.path.exists(target_dir):
                if "clean" in target:
                    df_clean = df_ml[df_ml["shop"] == "Steam"].copy()
                    df_clean.to_csv(target, index=False)
                else:
                    df_ml.to_csv(target, index=False)
                print(f"  [SYNC] Diperbarui -> {target}")
        except Exception as e:
            print(f"  [WARN] Gagal sync ke {target}: {e}")

    duration_min = (datetime.now() - start_time).total_seconds() / 60.0
    stats = {
        "games_target":       max_games,
        "games_attempted":    len(app_ids_to_scrape),
        "games_with_history": success_count,
        "games_failed":       fail_count,
        "total_rows":         len(df_ml),
        "unique_games_in_df": df_ml["app_id"].nunique(),
        "duration_minutes":   round(duration_min, 2),
    }

    print("\n" + "=" * 60)
    print(f"  Scraping & Feature Pipeline Selesai ({duration_min:.1f} menit)")
    print(f"  Total Game Unik   : {stats['unique_games_in_df']}")
    print(f"  Total Baris ML    : {stats['total_rows']}")
    print(f"  File Dataset Siap : {ML_READY_CSV}")
    print("=" * 60)

    # 4. MLflow Logging
    if use_mlflow:
        _log_to_mlflow(stats)

    return df_hist, df_meta, stats


# ══════════════════════════════════════════════════════════════════════════════
# 6. DAILY UPDATE PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
def run_update(use_mlflow: bool):
    """Update harga terkini hari ini tanpa scrape ulang seluruh histori."""
    print("[UPDATE] Menjalankan update harga terkini hari ini...")
    for p in [ML_READY_CSV, META_CSV]:
        if not os.path.exists(p):
            print(f"  [ERROR] {p} tidak ditemukan. Jalankan scraping penuh dulu.")
            return

    df_ml   = pd.read_csv(ML_READY_CSV)
    df_meta = pd.read_csv(META_CSV)
    df_ml["date"] = pd.to_datetime(df_ml["date"])

    df_meta["app_id"] = pd.to_numeric(df_meta["app_id"], errors="coerce")
    df_meta = df_meta.dropna(subset=["app_id"])
    df_meta["app_id"] = df_meta["app_id"].astype(int)

    all_app_ids = df_meta["app_id"].unique().tolist()
    app_id_to_name = df_meta.set_index("app_id")["name"].to_dict()
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    today_dt  = pd.to_datetime(today_str)

    print(f"  Mengambil harga hari ini ({today_str}) untuk {len(all_app_ids)} game...")

    session = requests.Session()
    session.headers.update(HEADERS)

    uuid_map = {}
    uuid_list = []
    for app_id in tqdm(all_app_ids, desc="  Lookup UUID"):
        uuid = lookup_uuid(app_id, session)
        if uuid:
            uuid_map[uuid] = (app_id, app_id_to_name.get(app_id, f"Game {app_id}"))
            uuid_list.append(uuid)
        time.sleep(0.05)

    if not uuid_list:
        print("  [WARN] Tidak ada UUID yang ditemukan.")
        return

    today_records = []
    chunk_size = 200
    for i in range(0, len(uuid_list), chunk_size):
        chunk = uuid_list[i:i + chunk_size]
        try:
            r = session.post(
                f"{BASE_URL}/games/prices/v3",
                params={"key": ITAD_API_KEY, "country": COUNTRY, "shops": 61, "deals": "true"},
                json=chunk,
                timeout=30
            )
            if r.status_code == 200:
                for item in r.json():
                    uuid = item.get("id")
                    meta = uuid_map.get(uuid)
                    if not meta:
                        continue
                    app_id, game_name = meta
                    deals = item.get("deals", [])
                    current_deal = next(
                        (d for d in deals if d.get("shop", {}).get("name") == "Steam"),
                        deals[0] if deals else None
                    )
                    if not current_deal:
                        continue
                    p_val = current_deal.get("price", {}).get("amount")
                    reg_val = current_deal.get("regular", {}).get("amount")
                    curr = current_deal.get("price", {}).get("currency", "IDR")
                    if p_val is not None:
                        p_float = float(p_val)
                        reg_float = float(reg_val) if reg_val is not None else p_float
                        if curr == "USD" or p_float < 500:
                            p_float *= 16000.0
                            reg_float *= 16000.0
                        today_records.append({
                            "app_id":       app_id,
                            "game_name":    game_name,
                            "date":         today_str,
                            "price_idr":    p_float,
                            "regular_idr":  reg_float,
                            "discount_pct": float(current_deal.get("cut", 0)),
                            "shop":         current_deal.get("shop", {}).get("name", "Steam"),
                        })
        except Exception as e:
            print(f"  [ERROR] Batch {i}: {e}")

    if not today_records:
        print("  [WARN] Tidak ada data harga baru.")
        return

    df_today = pd.DataFrame(today_records)
    df_today["date"] = pd.to_datetime(df_today["date"])

    app_ids_today = df_today["app_id"].unique()
    df_ml_filtered = df_ml[
        ~((df_ml["date"] == today_dt) & (df_ml["app_id"].isin(app_ids_today)))
    ].copy()

    df_updated = pd.concat([df_ml_filtered, df_today], ignore_index=True)
    df_updated = apply_features(df_updated, df_meta)
    df_updated.to_csv(ML_READY_CSV, index=False)

    for target in SYNC_TARGETS:
        try:
            if "clean" in target:
                df_updated[df_updated["shop"] == "Steam"].to_csv(target, index=False)
            else:
                df_updated.to_csv(target, index=False)
        except Exception:
            pass

    print(f"  [OK] {len(df_today)} harga hari ini ditambahkan. Total: {len(df_updated)} baris.")
    if use_mlflow:
        _log_to_mlflow({
            "mode": "daily_update",
            "date": today_str,
            "new_rows": len(df_today),
            "total_rows": len(df_updated),
        }, run_name=f"update_{today_str}")


# ══════════════════════════════════════════════════════════════════════════════
# 7. DAGSHUB MLFLOW TRACKING
# ══════════════════════════════════════════════════════════════════════════════
def _log_to_mlflow(stats: dict, run_name: Optional[str] = None):
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(EXPERIMENT_NAME)
        os.environ.setdefault("MLFLOW_TRACKING_USERNAME", DAGSHUB_USERNAME)
        os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", DAGSHUB_TOKEN)

        if run_name is None:
            run_name = f"mass_scrape_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        with mlflow.start_run(run_name=run_name):
            params  = {k: str(v) for k, v in stats.items() if isinstance(v, (str, bool))}
            metrics = {k: float(v) for k, v in stats.items() if isinstance(v, (int, float))}

            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            for csv_path in [HISTORY_CSV, META_CSV, ML_READY_CSV]:
                if os.path.exists(csv_path):
                    mlflow.log_artifact(csv_path, artifact_path="data")

        print(f"  [OK] MLflow run tercatat di DagsHub: {MLFLOW_TRACKING_URI}")
    except Exception as e:
        print(f"  [WARN] MLflow logging dilewati: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN CLI
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Steam Game Price Predictor — Enterprise-Grade Mass Scraper & Feature Pipeline"
    )
    parser.add_argument(
        "--max-games", type=int, default=DEFAULT_MAX_GAMES,
        help=f"Target jumlah game yang di-scrape (default: {DEFAULT_MAX_GAMES}, 0 untuk semua)"
    )
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help=f"Jumlah concurrent worker threads (default: {DEFAULT_WORKERS})"
    )
    parser.add_argument(
        "--since-days", type=int, default=DEFAULT_SINCE_DAYS,
        help=f"Rentang histori harga dalam hari (default: {DEFAULT_SINCE_DAYS} = ~5 tahun)"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Lanjutkan proses scraping dari checkpoint sebelumnya tanpa mengulang"
    )
    parser.add_argument(
        "--update-only", action="store_true",
        help="Hanya update harga terkini hari ini tanpa scrape ulang histori"
    )
    parser.add_argument(
        "--no-mlflow", action="store_true",
        help="Nonaktifkan tracking ke DagsHub MLflow"
    )
    args = parser.parse_args()

    use_mlflow = not args.no_mlflow

    print("=" * 65)
    print("  Steam Game Price Predictor — Enriched Mass Scraper Pipeline")
    print(f"  Target Games : {args.max_games if args.max_games > 0 else 'ALL'}")
    print(f"  Workers      : {args.workers} concurrent threads")
    print(f"  MLflow       : {'Aktif (' + MLFLOW_TRACKING_URI + ')' if use_mlflow else 'Nonaktif'}")
    print("=" * 65)

    if args.update_only:
        run_update(use_mlflow)
    else:
        run_mass_scrape(
            max_games=args.max_games,
            workers=args.workers,
            since_days=args.since_days,
            resume=args.resume,
            use_mlflow=use_mlflow,
        )

    print("\n[4/4] Selesai.")
    print("  Langkah selanjutnya untuk melatih model:")
    print("    python 01_train.py --input ml_ready_steam_clean.csv")


if __name__ == "__main__":
    main()