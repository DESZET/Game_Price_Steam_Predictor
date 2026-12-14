# Steam Game Price Predictor

[Open the Hugging Face Space](https://huggingface.co/spaces/DESZETT/GAME_PREDICTION) or run the app locally with Python 3.13.

~~~sh
cd proyek_mining
python -m pip install -r requirements.txt
python -m uvicorn GAME_PREDICTION.app:app --host 127.0.0.1 --port 8000
~~~

Open http://127.0.0.1:8000. Steam prices are requested for Indonesia when you ask for a prediction.

See the [training instructions](proyek_mining/README.md), [v2 analysis](proyek_mining/hasil_evaluasi_v2.md) and [evaluation metrics](proyek_mining/evaluation_metrics.json). The training snapshot is in `proyek_mining/dataset_steam/`. The top-level dataset is a separate collection.

The [deployment files](proyek_mining/GAME_PREDICTION/) match [Space revision 3964f9e](https://huggingface.co/spaces/DESZETT/GAME_PREDICTION/commit/3964f9ef20acf1e7cf7283714d678ef2ae6d73bb).
