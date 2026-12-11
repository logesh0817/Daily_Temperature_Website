# Daily Temperature Forecasting Web App

## Step 1 — Train and save the model
Open `Daily_Temperature_Forecasting_GRU_WebReady.ipynb` and run every cell. The final save cell creates:
- `saved_model/daily_temperature_gru.keras`
- `saved_model/minmax_scaler.pkl`
- `saved_model/metadata.json` (feature order, window size and held-out test MAE in °C)

Copy the generated `saved_model` folder into this app folder, replacing the placeholder folder.

## Step 2 — Project structure
```text
daily_temperature_web_app/
├── app.py
├── requirements.txt
├── README.md
├── DailyDelhiClimateTest.csv
└── saved_model/
    ├── daily_temperature_gru.keras
    ├── minmax_scaler.pkl
    └── metadata.json
```

## Step 3 — Run locally
```bash
python -m venv .venv
```
Windows: `.venv\Scripts\activate`  
macOS/Linux: `source .venv/bin/activate`

```bash
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL printed in the terminal (usually http://localhost:8501).

## Step 4 — App features
- Upload a CSV with `date, meantemp, humidity, wind_speed, meanpressure`.
- Or select a date range from `DailyDelhiClimateTest.csv`.
- Predict the next day's mean temperature.
- Plot the recent observed temperatures and highlight the forecast point.
- Show the held-out test MAE in °C.

The app reads the feature order and window size from the saved training metadata and uses the same fitted MinMaxScaler from training.

## Step 5 — Deploy on Streamlit Community Cloud
1. Push the app folder to a GitHub repository.
2. Include `app.py`, `requirements.txt`, `saved_model/` and optionally `DailyDelhiClimateTest.csv`.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Select your repository, branch and `app.py`.
5. Deploy.

If the `.keras` model is too large for normal GitHub upload, use Git LFS or another supported model-file hosting method. Only publish data and files you have permission to share.
