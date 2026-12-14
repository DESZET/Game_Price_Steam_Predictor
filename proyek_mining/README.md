# Steam Game Price Predictor

Prototype for estimating a Steam game's observed price and discount probability by month. Historical collection uses ITAD. Each web prediction requests the current Indonesian Steam Store price for both known and newly searched games.

## Training and evaluation

Install dependencies with `pip install -r requirements.txt`, then run:

```powershell
python 01_train.py --input dataset_steam/ml_ready_dataset.csv --no-plot
```

The training script rebuilds rolling and game-history features from prior records, uses a chronological 80/20 holdout, and writes the exact cutoff, features, metrics, and evaluation limitations to `evaluation_metrics.json`. The rolling window covers 30 prior records per game, and lag 7 means seven prior records. It trains a 300-tree Random Forest regressor for `price_idr` and a HistGradientBoosting classifier for `has_discount`. Baseline metrics are included in the price evaluation. This is a chronological one-record-ahead holdout, not a direct simulation of the full 12-month recommendation horizon; price results are conditional on each test row's recorded regular price, and recommendation counts are current metadata snapshots. Treat the printed metrics as current results; previous report values must be replaced unless reproduced by this run.

The resulting bundles are written to the project root and copied into `GAME_PREDICTION/`. The web app uses the same shared pipeline in `model_pipeline.py` and requires bundles with the current model version.

## Predict from the command line

```powershell
python 02_predict.py --game "Terraria" --no-plot
```

The CLI and web app compare 12 consecutive months starting with the current month in Jakarta. They highlight the earliest month with the lowest predicted price and report the probability of any discount separately.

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
