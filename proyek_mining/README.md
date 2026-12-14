# Steam Game Price Predictor

Prototype for estimating a Steam game's observed price and discount probability by month. Historical collection uses ITAD. Each web prediction requests the current Indonesian Steam Store price for both known and newly searched games.

## Training and evaluation

Install dependencies with `pip install -r requirements.txt`, then run:

```powershell
python 01_train.py --input dataset_steam/ml_ready_dataset.csv --no-plot
```

See [Hasil evaluasi v2](hasil_evaluasi_v2.md) and `evaluation_metrics.json`. Training uses the lowest observed price per game and date. The chronological event holdout uses the recorded regular price and prior information, with rolling windows of 30 records and lags of seven records. Random Forest estimates actual price and HistGradientBoosting classifies discounts. Separate calendar models use a fixed snapshot to estimate future price ratios and discounts. The single-origin simulation shows weak monthly discount detection.

The resulting bundles are written to the project root and copied into `GAME_PREDICTION/`. The web app uses the same shared pipeline in `model_pipeline.py` and requires bundles with the current model version.

## Predict from the command line

```powershell
python 02_predict.py --game "Terraria" --no-plot
```

The offline CLI uses the dataset end date and carries forward the latest quote. The web app uses a live Steam quote. Both show 11 estimates for upcoming first days of the month. The web app requires a live price and two prior dates for a purchase suggestion.

## Run the web app

```powershell
Set-Location GAME_PREDICTION
uvicorn app:app --host 0.0.0.0 --port 7860
```

The web app fetches the current Store listing on demand and displays its retrieval time in WIB. This is a fresh point-in-time lookup for each prediction, not a continuously streamed feed. If Steam cannot return a price, the app labels the dated historical fallback. ITAD history for a title outside the local dataset requires an `ITAD_API_KEY` environment variable. Set it in deployment secrets; do not commit the key.

## Optional credentials

Set `ITAD_API_KEY` only when scraping or fetching ITAD history. Set `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`, and optionally `MLFLOW_TRACKING_URI` to enable DagsHub logging. Training works without MLflow credentials.

PowerShell example for the current terminal session:

```powershell
$env:ITAD_API_KEY = "<your regenerated ITAD key>"
$env:MLFLOW_TRACKING_USERNAME = "<your DagsHub username>"
$env:MLFLOW_TRACKING_PASSWORD = "<your DagsHub token>"
```

Because credentials were previously present in source files, revoke or regenerate them at their providers before using this repository. Removing a key from current files does not remove it from Git history.
