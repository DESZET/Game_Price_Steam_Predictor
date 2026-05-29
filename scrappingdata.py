import requests
import pandas as pd
import time
import os
from datetime import datetime, timedelta
from tqdm import tqdm
import math

ITAD_API_KEY = "93669385c47901baecd5d4349707c6f7f34e7d5f"  # Menggunakan API key yang sudah ada di cell pertama
BASE_URL = "https://api.isthereanydeal.com"
COUNTRY = "ID"
DELAY = 1.0

OUTPUT_DIR = "dataset_steam"
os.makedirs(OUTPUT_DIR, exist_ok=True)


MAX_GAMES_TO_SCRAPE = 1000


def get_popular_steam_games(num_games_to_fetch=MAX_GAMES_TO_SCRAPE):
    game_list = {}

    url_template = "https://store.steampowered.com/search/results/?query&start={}&count={}&dynamic_data=&sort_by=_ASC&snr=1_7_7_230_7&filter=popular&category1=998&json=1"

    games_per_page = 100 # Maksimal hasil per halaman dari Steam API
    num_pages = math.ceil(num_games_to_fetch / games_per_page)

    print(f"Mengambil hingga {num_games_to_fetch} game Steam populer dari {num_pages} halaman...")

    fetched_count = 0
    # Menggunakan tqdm untuk menampilkan progress bar saat fetching halaman
    for page in tqdm(range(num_pages), desc="Fetching Steam Games"):
        start = page * games_per_page
        url = url_template.format(start, games_per_page)

        try:
            # Menambahkan header User-Agent untuk menghindari masalah blocking
            r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}, timeout=15)
            r.raise_for_status() # Akan memunculkan HTTPError untuk status kode 4xx/5xx

            # Attempt to parse JSON. If it fails, it means the response wasn't valid JSON.
            try:
                data = r.json()
            except requests.exceptions.JSONDecodeError:
                print(f"  [WARN] Gagal mengurai JSON dari halaman {page + 1}. Respons: {r.text[:200]}...")
                time.sleep(DELAY * 2)
                continue

            results = data.get("items", [])
            if not results:
                # If 'items' is empty, it could mean no more games or an issue.
                # Check if 'total_count' is 0 or less than expected 'start' to differentiate.
                total_count = data.get('total_count', 0)
                if total_count > 0 and start < total_count:
                    print(f"  [WARN] Halaman {page + 1} mengembalikan respons JSON tanpa 'items' meskipun 'total_count' adalah {total_count}. Data: {data}")
                    time.sleep(DELAY * 2)
                    continue
                else:
                    print(f"  [INFO] Tidak ada lagi game ditemukan setelah halaman {page + 1} atau 'items' kosong. Total count: {total_count}")
                    break # No more games to fetch

            for i, item in enumerate(results):


                app_id = item.get("appid")
                name = item.get("name")
                logo_url = item.get("logo")

                # If appid is not directly available, try to extract it from the logo URL
                if not app_id and logo_url and "/apps/" in logo_url:
                    try:
                        # Extract appid from URL like '.../apps/730/...' -> '730'
                        app_id_str = logo_url.split('/apps/')[1].split('/')[0]
                        app_id = int(app_id_str)
                    except (IndexError, ValueError):
                        app_id = None # Extraction failed

                if app_id and name and app_id not in game_list:
                    game_list[app_id] = name
                    fetched_count += 1

                if fetched_count >= num_games_to_fetch:
                    break # Mencapai jumlah game yang diinginkan

            print(f"  Berhasil mengambil {len(results)} game dari halaman {page + 1}. Total game unik saat ini: {len(game_list)}")

        except requests.exceptions.RequestException as e:
            print(f"  [ERROR] Kesalahan jaringan atau HTTP saat mengambil halaman {page + 1}: {e}")
            time.sleep(DELAY * 3) # Delay lebih lama lagi saat kesalahan jaringan
        except Exception as e:
            print(f"  [ERROR] Kesalahan tak terduga saat mengambil halaman {page + 1}: {e}")
            time.sleep(DELAY * 3)

        if fetched_count >= num_games_to_fetch:
            break

        time.sleep(DELAY) # Menghormati delay antar permintaan

    return game_list

GAME_LIST = get_popular_steam_games(MAX_GAMES_TO_SCRAPE)

print(f"Berhasil mengumpulkan daftar {len(GAME_LIST)} game unik untuk di-scrape.")


two_year_ago = (datetime.utcnow() - timedelta(days=730)).strftime("%Y-%m-%dT%H:%M:%SZ")


def lookup(app_id):
    url = f"{BASE_URL}/games/lookup/v1"
    try:
        r = requests.get(url, params={"key": ITAD_API_KEY, "appid": app_id}, timeout=10)
        r.raise_for_status()
        data = r.json()
        if data.get("found"):
            return data["game"]["id"]
    except Exception as e:
        print(f"  [ERROR] lookup appid {app_id}: {e}")
    return None


def get_history(uuid, app_id, name):
    url = f"{BASE_URL}/games/history/v2"

    params = {
        "key": ITAD_API_KEY,
        "id": uuid,
        "country": COUNTRY,
        "since": two_year_ago
    }

    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        data = r.json()
        rows = []

        for d in data:
            deal = d.get("deal", {})
            shop = d.get("shop", {})

            price = deal.get("price", {}).get("amount")
            regular = deal.get("regular", {}).get("amount")

            rows.append({
                "app_id": app_id,
                "game_name": name,
                "date": d.get("timestamp", "")[:10],
                "price_idr": price, # Changed from price_usd
                "regular_idr": regular, # Changed from regular_usd
                "discount_pct": deal.get("cut", 0),
                "shop": shop.get("name", "")
            })

        return rows
    except Exception as e:
        print(f"  [ERROR] history '{name}': {e}")
        return []


def steam_info(app_id):
    url = "https://store.steampowered.com/api/appdetails"

    try:
        r = requests.get(url, params={"appids": app_id, "cc": "id"}, timeout=10)
        data = r.json().get(str(app_id), {})

        if not data.get("success"):
            return {}

        d = data["data"]

        return {
            "app_id": app_id,
            "name": d.get("name"),
            "release_date": d.get("release_date", {}).get("date"),
            "genres": ", ".join([g["description"] for g in d.get("genres", [])])
        }
    except Exception as e:
        print(f"  [ERROR] Steam info {app_id}: {e}")
        return {}

all_history = []
meta_data = []

print(" START SCRAPING DATASET...")

for app_id, name in tqdm(GAME_LIST.items(), desc="Processing Games"):

    uuid = lookup(app_id)

    if not uuid:
        print(f"SKIP {name}")
        continue

    # history price
    hist = get_history(uuid, app_id, name)
    all_history.extend(hist)

    # metadata steam
    meta = steam_info(app_id)
    meta_data.append(meta)

    time.sleep(DELAY)


df_history = pd.DataFrame(all_history)
df_history["date"] = pd.to_datetime(df_history["date"])

df_history = df_history.sort_values(["app_id", "date"])

df_history.to_csv(f"{OUTPUT_DIR}/price_history_1year.csv", index=False)


df_meta = pd.DataFrame(meta_data)
df_meta.to_csv(f"{OUTPUT_DIR}/game_metadata.csv", index=False)


df_history["month"] = df_history["date"].dt.month
df_history["year"] = df_history["date"].dt.year

df_history["rolling_mean_30"] = df_history.groupby("app_id")["price_idr"].transform(
    lambda x: x.rolling(30, min_periods=1).mean()
)

df_history["rolling_min_30"] = df_history.groupby("app_id")["price_idr"].transform(
    lambda x: x.rolling(30, min_periods=1).min()
)

df_history["is_low_price"] = (
    df_history["price_idr"] <= df_history.groupby("app_id")["price_idr"].transform("min") * 1.1
).astype(int)

df_history.to_csv(f"{OUTPUT_DIR}/ml_ready_dataset.csv", index=False)


print("\nDONE!")
print(" price_history_1year.csv")
print(" game_metadata.csv")
print("ml_ready_dataset.csv")

"""### Log Eksperimen Pengumpulan Data

**Parameter Pengumpulan Data:**
-   **Maksimal Game yang Diambil:** `MAX_GAMES_TO_SCRAPE` = `1000`
-   **Kunci API ITAD Digunakan:** Ya (tersedia)
-   **Negara (ITAD API):** `COUNTRY` = `ID` (Indonesia)
-   **Penundaan Antar Permintaan API:** `DELAY` = `1.0` detik
-   **Data Historis yang Diambil:** 2 tahun ke belakang

**Ringkasan Hasil Pengumpulan Data:**
-   Berhasil mengumpulkan `len(GAME_LIST)` game unik dari Steam.
-   Dataset `price_history_1year.csv`, `game_metadata.csv`, dan `ml_ready_dataset.csv` telah dibuat/diperbarui di direktori `dataset_steam`.

### Perbarui Dataset Harga Game Harian

Sel ini berfungsi untuk memperbarui dataset `ml_ready_dataset.csv` dengan harga terbaru setiap hari. Proses ini meliputi:
1. Memuat `ml_ready_dataset.csv` dan `game_metadata.csv` yang sudah ada.
2. Mengambil harga saat ini untuk semua game yang ada di `game_metadata.csv` dari API IsThereAnyDeal.
3. Menggabungkan data harga baru ke `ml_ready_dataset.csv`, memastikan tidak ada duplikasi data untuk tanggal yang sama.
4. Menghitung ulang fitur-fitur `month`, `year`, `rolling_mean_30`, `rolling_min_30`, dan `is_low_price` untuk menjaga konsistensi data.
5. Menyimpan kembali dataset yang telah diperbarui ke `ml_ready_dataset.csv`.
"""

import requests
import pandas as pd
import time
import os
from datetime import datetime, timedelta

# --- Konfigurasi (menggunakan kembali dari sel sebelumnya) ---
# Pastikan OUTPUT_DIR, ITAD_API_KEY, BASE_URL, COUNTRY, DELAY sudah terdefinisi dari sel sebelumnya.
# Jika tidak, definisikan di sini:
ITAD_API_KEY = "93669385c47901baecd5d4349707c6f7f34e7d5f"
BASE_URL = "https://api.isthereanydeal.com"
COUNTRY = "ID"
DELAY = 1.0
OUTPUT_DIR = "dataset_steam"

ML_READY_FILE = os.path.join(OUTPUT_DIR, "ml_ready_dataset.csv")
META_FILE = os.path.join(OUTPUT_DIR, "game_metadata.csv")

# Pastikan direktori output ada
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Memulai proses pembaruan data harian...")

# --- Memuat dataset yang sudah ada ---
try:
    df_ml_ready = pd.read_csv(ML_READY_FILE)
    df_meta = pd.read_csv(META_FILE)
    print(f"  Loaded {len(df_ml_ready)} baris dari {ML_READY_FILE}")
    print(f"  Loaded {len(df_meta)} baris dari {META_FILE}")
except FileNotFoundError:
    print(f"Error: {ML_READY_FILE} atau {META_FILE} tidak ditemukan. Harap jalankan skrip scraping awal terlebih dahulu.")
    exit()

# Memastikan kolom 'date' bertipe datetime dan 'app_id' bertipe integer
df_ml_ready['date'] = pd.to_datetime(df_ml_ready['date'])
# FIX: Handle potential NaN or non-numeric values in 'app_id' before converting to int
df_meta['app_id'] = pd.to_numeric(df_meta['app_id'], errors='coerce') # Convert to numeric, forcing errors to NaN
df_meta = df_meta.dropna(subset=['app_id']) # Drop rows where app_id is NaN
df_meta['app_id'] = df_meta['app_id'].astype(int)

# --- Fungsi pembantu: lookup (disalin dari sel N8YIpqqRWEXh untuk self-containment) ---
def lookup(app_id):
    url = f"{BASE_URL}/games/lookup/v1"
    try:
        r = requests.get(url, params={"key": ITAD_API_KEY, "appid": app_id}, timeout=10)
        r.raise_for_status()
        data = r.json()
        if data.get("found"):
            return data["game"]["id"]
    except Exception as e:
        # print(f"  [ERROR] lookup appid {app_id}: {e}") # Komentar untuk output yang lebih bersih
        pass
    return None

# --- Fungsi pembantu baru/adaptasi untuk harga saat ini secara batch ---
def get_current_prices_batch_updated(app_ids_to_fetch, app_id_to_name_map):
    """
    Mengambil harga saat ini untuk sejumlah app_id dari endpoint ITAD prices/v3.
    """
    itad_uuids_to_process = []
    uuid_to_meta_map = {} # Peta UUID ke (app_id, game_name) untuk pemrosesan hasil

    print(f"  Mencari UUID untuk {len(app_ids_to_fetch)} game...")
    for app_id in app_ids_to_fetch:
        uuid = lookup(app_id)
        if uuid:
            itad_uuids_to_process.append(uuid)
            uuid_to_meta_map[uuid] = {"app_id": app_id, "game_name": app_id_to_name_map.get(app_id, f"Unknown Game {app_id}")}
        time.sleep(DELAY/2) # Delay lebih kecil untuk lookup

    if not itad_uuids_to_process:
        print("  Tidak ada UUID yang ditemukan untuk diproses.")
        return []

    url = f"{BASE_URL}/games/prices/v3"
    params = {"key": ITAD_API_KEY, "country": COUNTRY, "deals": "true"}
    today_records = []

    print(f"  Mengambil harga saat ini untuk {len(itad_uuids_to_process)} UUIDs...")
    try:
        r = requests.post(url, params=params, json=itad_uuids_to_process, timeout=30)
        r.raise_for_status()
        data = r.json()

        for item in data:
            uuid = item.get("id")
            meta = uuid_to_meta_map.get(uuid)
            if not meta:
                continue

            app_id = meta["app_id"]
            game_name = meta["game_name"]
            deals = item.get("deals", [])

            # Cari deal dari Steam atau deal pertama yang tersedia
            current_deal = None
            for deal in deals:
                if deal.get("shop", {}).get("name") == "Steam":
                    current_deal = deal
                    break

            if not current_deal and deals: # Jika tidak ada deal Steam, ambil deal pertama
                 current_deal = deals[0]

            if current_deal:
                price_info = current_deal.get("price", {})
                regular_info = current_deal.get("regular", {})

                today_records.append({
                    "app_id": app_id,
                    "game_name": game_name,
                    "date": datetime.utcnow().strftime("%Y-%m-%d"), # Tanggal hari ini
                    "price_usd": price_info.get("amount"),
                    "regular_usd": regular_info.get("amount"),
                    "discount_pct": current_deal.get("cut", 0),
                    "shop": current_deal.get("shop", {}).get("name", "Unknown")
                })

    except requests.exceptions.RequestException as e:
        print(f"  [ERROR] Kesalahan permintaan saat mengambil harga batch saat ini: {e}")
    except Exception as e:
        print(f"  [ERROR] Kesalahan tak terduga saat memproses harga batch saat ini: {e}")

    return today_records


# --- Persiapkan data untuk mengambil harga hari ini ---
# Ambil semua app_id unik dari metadata (yang berisi semua game yang di-scrape)
all_app_ids = df_meta['app_id'].unique().tolist()
app_id_to_name_map = df_meta.set_index('app_id')['name'].to_dict()

# Ambil harga hari ini
fetched_today_prices = get_current_prices_batch_updated(all_app_ids, app_id_to_name_map)
df_today_prices = pd.DataFrame(fetched_today_prices)

if not df_today_prices.empty:
    df_today_prices["date"] = pd.to_datetime(df_today_prices["date"])
    print(f"✅ Berhasil mengambil {len(df_today_prices)} entri harga baru untuk hari ini.")

    # --- Tambahkan data baru ke ml_ready_dataset yang sudah ada ---
    # Tentukan tanggal hari ini (sebagai objek datetime untuk perbandingan)
    today_date_dt = pd.to_datetime(datetime.utcnow().strftime("%Y-%m-%d"))

    # Saring entri yang ada untuk tanggal hari ini dan app_id yang baru diambil
    # Ini mencegah entri duplikat jika skrip dijalankan berkali-kali pada hari yang sama
    app_ids_in_today_fetch = df_today_prices['app_id'].unique()

    df_ml_ready_filtered = df_ml_ready[
        ~((df_ml_ready['date'] == today_date_dt) &
          (df_ml_ready['app_id'].isin(app_ids_in_today_fetch)))
    ].copy() # Gunakan .copy() untuk menghindari SettingWithCopyWarning

    df_updated = pd.concat([df_ml_ready_filtered, df_today_prices], ignore_index=True)

    # --- Terapkan ulang rekayasa fitur untuk konsistensi ---
    # Urutkan nilai terlebih dahulu untuk memastikan perhitungan rolling window yang benar
    df_updated = df_updated.sort_values(["app_id", "date"]).reset_index(drop=True)

    df_updated["month"] = df_updated["date"].dt.month
    df_updated["year"] = df_updated["date"].dt.year

    # Perhitungan rolling harus dilakukan per game (app_id)
    df_updated["rolling_mean_30"] = df_updated.groupby("app_id")["price_usd"].transform(
        lambda x: x.rolling(30, min_periods=1).mean()
    )

    df_updated["rolling_min_30"] = df_updated.groupby("app_id")["price_usd"].transform(
        lambda x: x.rolling(30, min_periods=1).min()
    )

    # Hitung ulang is_low_price berdasarkan harga minimum keseluruhan yang diperbarui
    df_updated["min_price_overall"] = df_updated.groupby("app_id")["price_usd"].transform("min")
    df_updated["is_low_price"] = (
        df_updated["price_usd"] <= df_updated["min_price_overall"] * 1.1
    ).astype(int)
    df_updated = df_updated.drop(columns=["min_price_overall"]) # Hapus kolom pembantu


    # Simpan DataFrame yang telah diperbarui
    df_updated.to_csv(ML_READY_FILE, index=False)
    print(f" Berhasil memperbarui {ML_READY_FILE} dengan harga hari ini. Total baris: {len(df_updated)}")

       # Tampilkan beberapa baris terakhir dari data yang diperbarui untuk konfirmasi
    print("\nHead dari ml_ready_dataset.csv yang diperbarui:")
    print(df_updated.tail().to_string())

else:
    print("⚠️ Tidak ada data harga baru yang diambil untuk hari ini. CSV tidak diperbarui.")

print("\n✅ Skrip pembaruan harian selesai.")