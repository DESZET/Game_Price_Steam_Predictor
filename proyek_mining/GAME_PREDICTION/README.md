---
title: GAME PREDICTION
emoji: 🎮
colorFrom: blue
colorTo: yellow
sdk: docker
pinned: false
---

FastAPI app for price regression and discount classification. Each prediction fetches the current Indonesian Steam Store price on demand, including titles already in the local dataset.

The first point is the current quote in Jakarta. Separate calendar models estimate the next 11 first-of-month prices and discount probabilities. Monthly discount detection was weak in the historical simulation (AUC 0.528). The first minimum predicted price wins ties. Each label includes the year. The zero-based `best_idx` equals the number of months to wait for that minimum. The API's `score` now represents relative price only (1 for the cheapest month). Discount probability refers to any discount and is displayed separately.

The purchase suggestion compares the minimum with the latest observed price. It suggests buying now if the minimum occurs this month or potential savings are at most 5%. At savings of 20% or more in a later month, the legacy code `TUNGGU_EVENT` indicates waiting until that month. It does not confirm a scheduled Steam sale. Otherwise the suggestion is to wait briefly.

The Space requires `app.py`, `model_pipeline.py`, `Dockerfile`, `requirements.txt`, the two model bundles, and `ml_ready_steam_clean.csv`. Generate the current bundles from the project root with `python 01_train.py`; the training script copies the matching bundles, dataset, and pipeline module into this directory.

Current prices are fetched from Steam when a user requests a prediction; this is an on-demand lookup, not a continuous price stream. The result shows when the price was fetched. If Steam is unavailable, the app labels the dated historical fallback. Titles outside the dataset can use ITAD price history when `ITAD_API_KEY` is configured; without it, the app can still show a live price, but forecasts and recommendations require a live quote and at least two previous dates.
